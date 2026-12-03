"""Table 1 and Figures 1 to 3 of the report, from the 100-image runs: table1.csv / table1.md (mean and
sample standard deviation per run), fig_crops_0883.png (centre crops of image 0883), fig_noise.png (metrics
against the noise level) and fig_dip_loss.png (mean DIP loss curves). Writes to results/report_2001bb9_n100.

Run from the project root; Figure 1 also needs DIV2K in data/DIV2K:
    PYTHONPATH=. .venv/bin/python analysis/make_report_assets.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data import load_hr, load_lr

OUT=Path('results/report_2001bb9_n100')
MAC=Path('results/mac_2001bb9_n100')
CONDITIONS=['clean_x8', 'low_x8', 'high_x8', 'clean_x16']
COND_ARGS={'clean_x8': (8, 'clean'), 'low_x8': (8, 'low'), 'high_x8': (8, 'high'), 'clean_x16': (16, 'clean')}
COND_LABEL={'clean_x8': '×8 clean', 'low_x8': '×8 low noise', 'high_x8': '×8 high noise', 'clean_x16': '×16 clean'}
METHODS=['bicubic', 'dip', 'siren', 'swinir']
LABEL={'bicubic': 'Bicubic', 'dip': 'DIP', 'siren': 'SIREN', 'swinir': 'SwinIR', 'swinir_4-4': 'SwinIR 4-4'}
COLOR={'bicubic': '#2a78d6', 'dip': '#eb6834', 'siren': '#1baf7a', 'swinir': '#eda100'}
MARKER={'bicubic': 'o', 'dip': 's', 'siren': '^', 'swinir': 'D'}
RUNS={
    **{('bicubic', c): MAC / f'main/bicubic_{c}' for c in CONDITIONS},
    **{('swinir', c): MAC / f'main/swinir_{c}' for c in CONDITIONS[:3]},
    ('swinir', 'clean_x16'): MAC / 'main/swinir_clean_x16_2-8',
    ('swinir_4-4', 'clean_x16'): MAC / 'ablation/swinir_clean_x16_4-4',
    **{('siren', c): Path(f'results/pod_2001bb9_n100/results/siren_{c}') for c in CONDITIONS},
    **{('dip', c): Path(f'results/pod_2001bb9_n100/results/dip_{c}') for c in CONDITIONS},
}
IDS=Path('test_ids.txt').read_text().split()[:100]
CROP_ID, CROP=IDS[0], 256

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9a9a96', 'axes.labelcolor': '#3d3d3a', 'xtick.color': '#5f5f5b',
                     'ytick.color': '#5f5f5b', 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6})


def metrics(method, cond):
    with (RUNS[(method, cond)] / 'metrics.csv').open() as f:
        rows={r['image_id']: r for r in csv.DictReader(f)}
    assert sorted(rows)==sorted(IDS)
    return {k: np.array([float(rows[i][k]) for i in IDS]) for k in ('psnr', 'ssim', 'lpips', 'runtime_s')}


table=[]
for cond in CONDITIONS:
    for method in METHODS + (['swinir_4-4'] if cond=='clean_x16' else []):
        m=metrics(method, cond)
        table.append({'condition': cond, 'method': method, 'images': len(IDS),
                      **{f'{k}_mean': m[k].mean() for k in m}, **{f'{k}_std': m[k].std(ddof=1) for k in m}})
with (OUT / 'table1.csv').open('w', newline='') as f:
    writer=csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
lines=['| Condition | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Time (s) |', '|---|---|---|---|---|---|']
for r in table:
    lines.append(f"| {COND_LABEL[r['condition']]} | {LABEL[r['method']]} | {r['psnr_mean']:.2f} ± {r['psnr_std']:.2f} | "
                 f"{r['ssim_mean']:.3f} ± {r['ssim_std']:.3f} | {r['lpips_mean']:.3f} ± {r['lpips_std']:.3f} | "
                 f"{r['runtime_s_mean']:.2f} |")
(OUT / 'table1.md').write_text('\n'.join(lines) + '\n')

fig, axes=plt.subplots(len(CONDITIONS), 6, figsize=(12, 8.4))
for row, cond in enumerate(CONDITIONS):
    scale, noise=COND_ARGS[cond]
    sr={m: plt.imread(RUNS[(m, cond)] / f'{CROP_ID}.png')[..., :3] for m in METHODS}
    h, w=sr['bicubic'].shape[:2]
    y, x=(h - CROP) // 2, (w - CROP) // 2
    lr=load_lr('data/DIV2K', 'valid', CROP_ID, scale, noise, 123)
    lr_up=np.repeat(np.repeat(lr, scale, 0), scale, 1)
    panels=[('LR (nearest)', lr_up)] + [(LABEL[m], sr[m]) for m in METHODS]
    panels.append(('HR', load_hr('data/DIV2K', 'valid', CROP_ID, (h, w))))
    for col, (name, img) in enumerate(panels):
        ax=axes[row, col]
        ax.imshow(np.clip(img[y:y + CROP, x:x + CROP], 0, 1), interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        if row==0:
            ax.set_title(name)
        if col==0:
            ax.set_ylabel(COND_LABEL[cond])
fig.tight_layout()
fig.savefig(OUT / f'fig_crops_{CROP_ID}.png', dpi=200)
plt.close(fig)

sigmas=[0, 0.01, 0.05]
fig, axes=plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (key, name) in zip(axes, [('psnr', 'PSNR (dB) ↑'), ('ssim', 'SSIM ↑'), ('lpips', 'LPIPS ↓')]):
    ends={}
    for method in METHODS:
        values=[metrics(method, c)[key].mean() for c in CONDITIONS[:3]]
        ax.plot(sigmas, values, color=COLOR[method], marker=MARKER[method], markersize=6, linewidth=2)
        ends[method]=values[-1]
    # Spread the end labels apart vertically (at least 9 points) so that close values stay readable.
    lo, hi=ax.get_ylim()
    points_per_unit=ax.get_window_extent().height * 72 / fig.dpi / (hi - lo)
    order=sorted(ends, key=ends.get)
    placed=[]
    for method in order:
        y=ends[method] * points_per_unit
        if placed and y - placed[-1] < 9:
            y=placed[-1] + 9
        placed.append(y)
    centre=(sum(ends[m] * points_per_unit for m in order) - sum(placed)) / len(order)
    for method, y in zip(order, placed):
        ax.annotate(LABEL[method], (sigmas[-1], ends[method]), xytext=(6, y + centre - ends[method] * points_per_unit),
                    textcoords='offset points', va='center', fontsize=8, color='#3d3d3a')
    ax.set_xticks(sigmas)
    ax.set_xlabel('Noise σ on the ×8 LR input')
    ax.set_title(name)
    ax.set_xlim(-0.003, 0.064)
fig.tight_layout()
fig.savefig(OUT / 'fig_noise.png', dpi=200)
plt.close(fig)

fig, ax=plt.subplots(figsize=(5.5, 3.4))
final={}
for cond, color in zip(CONDITIONS[:3], ['#2a78d6', '#eb6834', '#1baf7a']):
    curves=np.array([np.loadtxt(RUNS[('dip', cond)] / f'{i}_loss.txt') for i in IDS])
    mean=curves.mean(0)
    final[cond]=mean[-1]
    ax.plot(np.arange(1, len(mean) + 1), mean, color=color, linewidth=2)
    offset={'clean_x8': -6, 'low_x8': 6, 'high_x8': 0}[cond]
    ax.annotate(COND_LABEL[cond], (len(mean), mean[-1]), xytext=(6, offset), textcoords='offset points',
                va='center', fontsize=8, color='#3d3d3a')
for sigma in (0.01, 0.05):
    ax.axhline(sigma ** 2, color='#9a9a96', linewidth=1, linestyle='--')
    ax.annotate(f'σ² = {sigma ** 2:g}', (5, sigma ** 2), xytext=(0, 3), textcoords='offset points', fontsize=8,
                color='#5f5f5b')
ax.set_yscale('log')
ax.set_xlabel('DIP iteration')
ax.set_ylabel('MSE to the LR input (mean of 100 images)')
ax.set_xlim(0, 590)
fig.tight_layout()
fig.savefig(OUT / 'fig_dip_loss.png', dpi=200)
plt.close(fig)

print((OUT / 'table1.md').read_text())
print('DIP final mean loss', {k: f'{v:.2e}' for k, v in final.items()})
