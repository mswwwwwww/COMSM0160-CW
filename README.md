# DIV2K x8 / x16 Super-Resolution
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)

Coursework for COMSM0160 Advanced Visual AI. Compares unsupervised, per-image super-resolution methods on the DIV2K bicubic x8 track, and studies how they behave under additive noise and a harder x16 setting.

---

## Methods

| Method | Type | Trained on external data? | Notes |
|--------|------|---------------------------|-------|
| Bicubic | Interpolation | No | Reference baseline |
| Deep Image Prior (DIP) | Model-based / untrained CNN | No | Skip encoder-decoder; loss = MSE(bicubic↓(net(z)), LR) |
| SIREN | Implicit neural representation | No | Fits LR pixel coordinates → RGB, then queries the dense HR grid |

---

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

---

## Dataset

Download the following from the [DIV2K page](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (NTIRE 2018, Track 1, bicubic x8) and unzip them under `data/DIV2K/`:

```text
data/DIV2K/
├── DIV2K_train_HR/        0001.png ... 0800.png
├── DIV2K_train_LR_x8/     0001x8.png ... 0800x8.png
├── DIV2K_valid_HR/        0801.png ... 0900.png
└── DIV2K_valid_LR_x8/     0801x8.png ... 0900x8.png
```

The x16 inputs are made on the fly from the official x8 images (see below); nothing is written back to the dataset.

---

## Experiments

| Experiment | Input to the method | Option |
|------------|---------------------|--------|
| Clean x8 | Official x8 LR | `--condition clean --scale 8` |
| Low noise x8 | x8 LR + Gaussian noise, σ = 0.01 | `--condition low` |
| High noise x8 | x8 LR + Gaussian noise, σ = 0.05 | `--condition high` |
| Clean x16 | x8 LR downscaled by 2 (bicubic, antialiased) | `--scale 16` |

- Noise is added to the LR image in [0, 1] and clipped back to [0, 1]. Its seed depends only on the image ID (`--noise-seed`, default 123), so every method sees exactly the same noisy input.
- For x16, an odd last row/column of the x8 image is dropped before downscaling.
- The HR image is cropped from its top-left corner to `scale × LR size`; it is only read after the reconstruction is finished.

---

## Running

```bash
python run.py --method <bicubic|dip|siren> --ids <image IDs> [--condition clean|low|high] [--scale 8|16]
```

Example:

```bash
python run.py --method dip --ids 0801 0806 0811 --condition high
```

Outputs go to `results/<method>_<condition>_x<scale>/`:

| File | Content |
|------|---------|
| `<id>.png` | SR image |
| `<id>_loss.txt` | Loss per optimisation step (DIP, SIREN) |
| `metrics.csv` | PSNR / SSIM / LPIPS and runtime per image |
| `config.json` | Arguments used for the run |

Default settings: DIP 500 steps, Adam lr 0.01; SIREN 2000 steps, Adam lr 1e-4; model seed 0. Use `--steps` to change the number of steps and `--device` to choose the device (CUDA is used when available).

On an NVIDIA A40, one full-size DIV2K image (≈1400×2040 output) took about 6.5 min and 22 GB GPU memory with DIP, and about 20 s with SIREN.

---

## Evaluation

| Metric | Better | Setting |
|--------|--------|---------|
| PSNR | Higher | RGB, data range 1 |
| SSIM | Higher | RGB, 11×11 Gaussian window, σ = 1.5 |
| LPIPS | Lower | AlexNet, v0.1 |

SR outputs are clipped to [0, 1] before scoring. No border is cropped.

---

## Tables and Figures

```bash
# mean / std of every run in results/  ->  results/summary.csv
python plot.py table

# zoomed crops of one image, box = x y width height (in HR pixels)
python plot.py crops --id 0801 --box 900 500 256 256 --runs bicubic_clean_x8 dip_clean_x8 siren_clean_x8
```

---

## Tests

Quick CPU checks on tiny synthetic images:

```bash
python -m unittest discover tests
```

---

## Project Structure

```text
├── data.py            # DIV2K loading, x16 downscaling, Gaussian noise
├── methods.py         # bicubic, DIP and SIREN
├── metrics.py         # PSNR, SSIM, LPIPS
├── run.py             # command-line entry point
├── plot.py            # summary table and crop figures
├── models/
│   ├── dip/           # DIP skip network (course lab code)
│   └── siren.py       # SIREN (course lab code)
└── tests/test_smoke.py
```

---

## Code Sources

| File | Source |
|------|--------|
| `models/dip/common.py`, `downsampler.py`, `skip.py` | Unmodified from the COMSM0160 Week 2 DIP lab, which is based on the [Deep Image Prior](https://github.com/DmitryUlyanov/deep-image-prior) code (Ulyanov et al., 2018) |
| `models/siren.py` | Unmodified from the COMSM0160 Lab 7 INR notebook, based on [SIREN](https://github.com/vsitzmann/siren) (Sitzmann et al., 2020) |
| `dip()` and `siren()` in `methods.py` | Training loops adapted from the same labs; the changes for super-resolution are described in comments |
| LPIPS | [`lpips`](https://github.com/richzhang/PerceptualSimilarity) package (Zhang et al., 2018) |
