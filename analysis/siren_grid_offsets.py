"""SIREN coordinate-grid analysis (Section 2.2.3 / 3.4.1), computed from the grids alone.

For every test image, find where each LR sample of models.siren.get_mgrid lands on the HR grid and
compare with the pixel-centre position (j + 0.5) * s - 0.5 that DIV2K's bicubic downsampling assumes.
An image is "shifted" when the two LR side lengths differ by an odd number, so the centre crop of the
shorter side moves by half a step. Also reports the median per-image PSNR gap bicubic - SIREN for the
shifted and the other images. This analysis was not planned before the runs.

    PYTHONPATH=. .venv/bin/python analysis/siren_grid_offsets.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path('results/report_2001bb9_n100')
PODS = Path('results/pod_2001bb9_n100/results')
MAC = Path('results/mac_2001bb9_n100/main')
IDS = Path('test_ids.txt').read_text().split()


def axes(h, w):
    """Row and column coordinates produced by get_mgrid(h, w): linspace on the longer side, centre crop."""
    n = max(h, w)
    grid = np.linspace(-1, 1, n)
    start = int((n - min(h, w)) / 2)
    short = grid[start:start + min(h, w)]
    return (grid, short) if h >= w else (short, grid)


def max_offset(h, w, s):
    lr, hr = axes(h, w), axes(s * h, s * w)
    worst = 0.0
    for c_lr, c_hr in zip(lr, hr):
        landed = np.interp(c_lr, c_hr, np.arange(len(c_hr)))
        ideal = (np.arange(len(c_lr)) + 0.5) * s - 0.5
        worst = max(worst, float(np.abs(landed - ideal).max()))
    return worst


def psnr(run):
    with (run / 'metrics.csv').open() as f:
        return {r['image_id']: float(r['psnr']) for r in csv.DictReader(f)}


def median_gap(bicubic, siren, ids):
    return float(np.median([bicubic[i] - siren[i] for i in ids])) if ids else None


summary = {}
for n in (30, 100):
    ids = IDS[:n]
    for scale, cond in ((8, 'clean_x8'), (16, 'clean_x16')):
        sizes = {}
        for i in ids:
            w, h = Image.open(f'data/DIV2K/DIV2K_valid_LR_x8/{i}x8.png').size
            sizes[i] = (h // 2, w // 2) if scale == 16 else (h, w)
        shifted = [i for i in ids if (max(sizes[i]) - min(sizes[i])) % 2 == 1]
        others = [i for i in ids if i not in shifted]
        siren, bicubic = psnr(PODS / f'siren_{cond}'), psnr(MAC / f'bicubic_{cond}')
        summary[f'n{n}_x{scale}'] = {
            'images': n, 'shifted': len(shifted), 'shifted_ids': shifted,
            'max_offset_hr_px': round(max(max_offset(*sizes[i], scale) for i in ids), 2),
            'median_psnr_gap_bicubic_minus_siren_shifted_db': median_gap(bicubic, siren, shifted),
            'median_psnr_gap_bicubic_minus_siren_others_db': median_gap(bicubic, siren, others)}
(OUT / 'siren_grid_offsets.json').write_text(json.dumps(summary, indent=1))
for k, v in summary.items():
    print(k, {a: b for a, b in v.items() if a != 'shifted_ids'})
