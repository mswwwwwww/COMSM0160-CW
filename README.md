# DIV2K x8 / x16 super-resolution
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)

Coursework for COMSM0160 Advanced Visual AI. Compares per-image DIP and SIREN with a pretrained SwinIR on the DIV2K bicubic x8 track, and studies how they behave under additive noise and a harder x16 setting.

## Methods

| Method | Type | Trained on external data? | Notes |
|--------|------|---------------------------|-------|
| Bicubic | Interpolation | No | Reference baseline |
| Deep Image Prior (DIP) | Model-based / untrained CNN | No | Skip encoder-decoder; loss = MSE(bicubic↓(net(z)), LR) |
| SIREN | Implicit neural representation | No | Fits LR pixel coordinates → RGB, then queries the dense HR grid |
| SwinIR | Pretrained classical SR Transformer | Yes: DIV2K training split | Official SwinIR-M x2/x4/x8; inference only |

## Setup

```bash
python3 -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

On first use, LPIPS downloads the pretrained AlexNet weights through torchvision.

## Dataset

Download the following from the [DIV2K page](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (NTIRE 2018, Track 1, bicubic x8) and unzip them under `data/DIV2K/`:

```text
data/DIV2K/
├── DIV2K_train_HR/        0001.png ... 0800.png
├── DIV2K_train_LR_x8/     0001x8.png ... 0800x8.png
├── DIV2K_valid_HR/        0801.png ... 0900.png
└── DIV2K_valid_LR_x8/     0801x8.png ... 0900x8.png
```

The x16 inputs are made on the fly from the official x8 images and are not saved.

## Experiments

### Test images

`test_ids.txt` lists the 100 validation images in a fixed random order, so the choice does not depend on any scores:

```python
np.random.default_rng(0).permutation(np.arange(801, 901))   # NumPy 2.5.4
```

All four methods are evaluated on all 100 images. The runs were done in two batches with the same code (commit `2001bb9`) and the same settings. The first batch used the first 30 IDs, a number fixed before any formal run from the DIP cost (about 6.5 min per image and condition on an A40). After the 30-image analysis there was enough GPU time left, so every run was extended with `--resume` to the remaining 70. The first 30 rows of every `metrics.csv` are unchanged by the extension, and `analysis/robustness_30_vs_100.py` compares the statistical conclusions of the two sample sizes.

The first 30 are:

```text
0883 0837 0821 0806 0894 0817 0895 0853 0873 0891
0884 0814 0882 0838 0812 0811 0876 0809 0828 0810
0898 0824 0823 0820 0851 0899 0886 0845 0872 0805
```

0801 was used for development checks (for example to test the SwinIR pipeline). It is not among the first 30, but it is part of the 100-image test set. Training images such as 0001 are never used for testing, because the SwinIR checkpoints were trained on them.

### Conditions

| Experiment | Input to the method | Option |
|------------|---------------------|--------|
| Clean x8 | Official x8 LR | `--condition clean --scale 8` |
| Low noise x8 | x8 LR + Gaussian noise, σ = 0.01 | `--condition low` |
| High noise x8 | x8 LR + Gaussian noise, σ = 0.05 | `--condition high` |
| Clean x16 | x8 LR downscaled by 2 (bicubic, antialiased), rounded to 8 bits | `--scale 16` |

- Noise is added to the LR image in [0, 1] and clipped back to [0, 1]. Its seed depends only on the image ID (`--noise-seed`, default 123), so every method sees exactly the same noisy input.
- For x16, an odd last row/column of the x8 image is dropped before downscaling. The result is rounded to 8 bits, the same precision as the official LR PNGs, so the input is identical on every machine and PyTorch version.
- The HR image is cropped from its top-left corner to `scale × LR size`; it is only read after the reconstruction is finished.

## Running

```bash
python run.py --method <bicubic|dip|siren|swinir> --ids <image IDs> [--condition clean|low|high] [--scale 8|16]
```

Example:

```bash
python run.py --method dip --ids 0801 0806 0811 --condition high
```

Outputs go to `results/<method>_<condition>_x<scale>/` (or `--output`). An existing output directory is never overwritten. With `--resume`, the run adds only the images that are not yet in its `metrics.csv`, and stops if the settings differ from the saved `config.json`. This is how an interrupted run continues, or a run grows from 30 to 100 images.

`run_all.sh` runs every condition for one method on the first N test images (plus the 4-4 cascade for SwinIR), with `--resume`, so the same command also continues after an interruption:

```bash
./run_all.sh dip 100
./run_all.sh siren 100
./run_all.sh swinir 100 --device cpu
./run_all.sh bicubic 100
```

| File | Content |
|------|---------|
| `<id>.png` | SR image |
| `<id>_loss.txt` | Loss per optimisation step (DIP, SIREN) |
| `metrics.csv` | PSNR / SSIM / LPIPS and runtime per image |
| `config.json` | Settings of the run (and SwinIR checkpoint hashes) |

Default settings: DIP 500 steps, Adam lr 0.01; SIREN 2000 steps, Adam lr 1e-4; model seed 0. Use `--steps` to change the number of steps and `--device` to choose the device (CUDA is used when available).

On an NVIDIA A40, training image 0001 (1400×2040 output) took 387 s with DIP, using 21 GiB of GPU memory at peak, and 20 s with SIREN. These times cover fitting and reconstruction, not loading or scoring.

### SwinIR

SwinIR is used for inference only. It uses the official classical SR models that were trained on the 800 DIV2K training images; the DF2K models, which also saw Flickr2K, are left out. Download them from the [v0.0 release](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) into `checkpoints/swinir/`, which Git ignores:

```bash
mkdir -p checkpoints/swinir
for s in 2 4 8; do
  curl -fL -o checkpoints/swinir/001_classicalSR_DIV2K_s48w8_SwinIR-M_x$s.pth \
    https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x$s.pth
done
shasum -a 256 checkpoints/swinir/*.pth
```

| Checkpoint | SHA-256 |
|------------|---------|
| `..._SwinIR-M_x2.pth` | `ac6d4895f73aa1b3d563937e29dcedcfdff4d401280e248f23db3c6f68e8343b` |
| `..._SwinIR-M_x4.pth` | `129dc773ba2d4c07f3eb0bb116fbe692011b7cc072d9ca12797cd3748198610a` |
| `..._SwinIR-M_x8.pth` | `3c3ae9238a7125e52aab457df052aa8981adb2fb8e42b6d4112a96b3c19432d7` |

- x8 uses the x8 model directly, with the same weights for every noise level and no denoiser or fine-tuning.
- There is no official x16 model, so x16 runs two stages: x2 then x8 (`--swinir-cascade 2-8`, the default and main setting) or x4 then x4 (`4-4`, an ablation). x2 then x8 was picked as the main setting during planning. Both cascades were later tried on 0801 while testing the code, and the choice stayed the same. The second stage is fed a reconstructed image, whereas it was trained on bicubic LR.
- Each stage uses the official test-time flip padding and is cropped to exactly `scale × input size`. Images between stages stay float32 in [0, 1].
- SwinIR is scored with the same RGB metrics as the other methods. The official repository scores on the Y channel with border cropping, so its published numbers are not directly comparable.
- `config.json` records the SHA-256 of each checkpoint used. `runtime_s` for the first image includes loading the checkpoints (under 1 s each on CPU).

```bash
python run.py --method swinir --ids 0883 0837 --condition high
python run.py --method swinir --ids 0883 0837 --scale 16 --swinir-cascade 4-4
```

`timm==1.0.24` is pinned for the imports in the official network file, which may print deprecation warnings.

## Evaluation

| Metric | Better | Setting |
|--------|--------|---------|
| PSNR | Higher | RGB, data range 1 |
| SSIM | Higher | RGB, 11×11 Gaussian window, σ = 1.5 |
| LPIPS | Lower | AlexNet, v0.1 |

SR outputs are clipped to [0, 1] before scoring. No border is cropped.

## Tables and figures

```bash
# mean / std over the first N test images of every run in results/  ->  results/summary_<N>.csv
python plot.py table --images 30
python plot.py table --images 100

# zoomed crops of one image, box = x y width height (in HR pixels)
python plot.py crops --id 0883 --box 900 500 256 256 --runs bicubic_clean_x8 dip_clean_x8 siren_clean_x8 swinir_clean_x8
```

## Analysis scripts

The scripts in `analysis/` produce the statistics, tables and figures in the report from the saved runs. They only read results. Run them from the project root after all runs are complete:

```bash
# paired Wilcoxon signed-rank tests with Holm correction, on the first N images (default 100)
python analysis/paired_stats.py 100
python analysis/paired_stats.py 30

# Table 1 (mean ± std) and Figures 1-3 of the report
PYTHONPATH=. python analysis/make_report_assets.py

# which images have a shifted SIREN coordinate grid, and the PSNR gap to bicubic on them
PYTHONPATH=. python analysis/siren_grid_offsets.py

# which test decisions change between 30 and 100 images (needs both paired_stats.py outputs)
PYTHONPATH=. python analysis/robustness_30_vs_100.py
```

The input and output folders are set at the top of each script (`results/mac_2001bb9_n100`, `results/pod_2001bb9_n100`, and so on); change them if your runs are stored elsewhere.

`analysis/run_records/` keeps the scripts that were actually used to launch and check the formal runs, as they were run. They are included for transparency rather than for reuse, and the paths inside them point to the original result folders:

| Folder | Content |
|--------|---------|
| `first_30_mac/` | Bicubic and SwinIR batch on the Mac for the first 30 images, and its integrity check (SHA-256 of source and data before and after) |
| `first_30_runpod/` | DIP and SIREN batch on the RunPod A40, preflight check, progress monitor and result check (`check_results.py` was also used for the 70-image extension) |
| `extension_70_mac/` | Bicubic and SwinIR extension to 100 images on the Mac |
| `extension_70_runpod/` | DIP and SIREN extension to 100 images on the A40 pods |
| `checks/` | Recomputation of all bicubic and SwinIR results (first 30 and the 70 added), independent rescoring of saved PNGs, and the Mac / pod audit of the x16 inputs |

## Tests

Quick CPU checks on tiny synthetic images:

```bash
python -m unittest discover tests
```

The SwinIR tests are skipped unless all three checkpoints are present. Setting `OMP_NUM_THREADS=1` makes the tiny-image tests faster on CPU.

## Project structure

```text
├── data.py            # DIV2K loading, x16 downscaling, Gaussian noise
├── methods.py         # bicubic, DIP, SIREN, SwinIR
├── metrics.py         # PSNR, SSIM, LPIPS
├── run.py             # command-line entry point
├── run_all.sh         # all conditions of one method on the first N images
├── plot.py            # summary table and crop figures
├── test_ids.txt       # fixed order of the 100 validation images
├── analysis/          # statistics, report tables and figures, run records
├── models/
│   ├── dip/           # DIP skip network (course lab code)
│   ├── siren.py       # SIREN (course lab code)
│   ├── swinir.py      # SwinIR network (official, unmodified)
│   └── SWINIR_LICENSE.txt
└── tests/test_smoke.py
```

## Code sources

| File | Source |
|------|--------|
| `models/dip/common.py`, `downsampler.py`, `skip.py` | Unmodified from the COMSM0160 Week 2 DIP lab, which is based on the [Deep Image Prior](https://github.com/DmitryUlyanov/deep-image-prior) code (Ulyanov et al., 2018) |
| `models/siren.py` | Unmodified from the COMSM0160 Lab 7 INR notebook, based on [SIREN](https://github.com/vsitzmann/siren) (Sitzmann et al., 2020) |
| `dip()` and `siren()` in `methods.py` | Training loops adapted from the same labs; the changes for super-resolution are described in comments |
| LPIPS | [`lpips`](https://github.com/richzhang/PerceptualSimilarity) package (Zhang et al., 2018) |
| `models/swinir.py` | [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR), original `models/network_swinir.py`, commit `6545850fbf8df298df73d81f3e8cba638787c8bd`; Apache-2.0, license included in `models/SWINIR_LICENSE.txt` |
| SwinIR checkpoints | [Official v0.0 release](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0), `001_classicalSR_DIV2K_s48w8_SwinIR-M_x{2,4,8}.pth` (Liang et al., 2021) |
| SwinIR functions in `methods.py` | Model configuration and test-time padding follow the official `main_test_swinir.py` at the same commit |

## Submission contents

- `report/wr23070.pdf` is the report.
- `results/` contains the numbers behind the report. For every 100-image run there is `metrics.csv` (per-image PSNR, SSIM, LPIPS and time), `config.json`, the output for image 0883 used in Figure 1, and the per-iteration loss files for DIP and SIREN. The other SR images are left out because of size.
- The report uses the 100-image results: `results/mac_2001bb9_n100` (Bicubic and SwinIR, M2 Pro CPU), `results/pod_2001bb9_n100` (DIP and SIREN, A40 GPU), `results/paired_stats_2001bb9_n100` (paired tests) and `results/report_2001bb9_n100` (Table 1, Figures 1 to 3, SIREN grid offsets and the 30 vs 100 comparison).
- Apart from the checks listed next, the folders without `_n100` hold the earlier 30-image results (same code version), which the 30 vs 100 comparison in Section 3.4.5 of the report uses. They keep only `metrics.csv` and `config.json`: the 100-image runs were extended from them with `--resume`, so their 0883 outputs and loss files are the same files as in the `_n100` folders.
- `results/rescore_check_2001bb9` (first 30 images) and `results/rescore_check_2001bb9_n100` (70 added images) hold the recomputation of every bicubic and SwinIR result, and `results/cross_device_audit_2001bb9` the Mac / pod comparison of the inputs (Section 3.3 of the report). The large input arrays the audit reads are left out because of size.
- `analysis/` holds the scripts that compute these files (see Analysis scripts above). They need DIV2K in `data/DIV2K` and are run from the project root.
- DIV2K and the SwinIR checkpoints are not included. See Dataset and SwinIR above for how to get them.
