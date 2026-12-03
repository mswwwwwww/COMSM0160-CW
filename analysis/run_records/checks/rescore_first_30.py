"""Independent rescoring: read every saved SR PNG, score it against the HR image with metrics.evaluate,
and compare with the row that run.py wrote to metrics.csv. Reads results only; writes rescore.csv and
summary.json next to this file.

    PYTHONPATH=. .venv/bin/python results/rescore_check_2001bb9/rescore.py <results root> [<results root> ...]

The CSV scores were computed on the float output before it was saved as 8-bit PNG, so small differences
are expected. Bounds for flagging a row: PSNR 0.02 dB, SSIM 0.001, LPIPS 0.002.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from data import load_hr
from metrics import evaluate, load_lpips

OUT = Path('results/rescore_check_2001bb9')
BOUNDS = {'psnr': 0.02, 'ssim': 0.001, 'lpips': 0.002}
lpips_model = load_lpips('cpu')
rows = []
for root in map(Path, sys.argv[1:]):
    for metrics_file in sorted(root.glob('*/*/metrics.csv')) + sorted(root.glob('*/metrics.csv')):
        run = metrics_file.parent
        with metrics_file.open() as f:
            for r in csv.DictReader(f):
                sr = np.asarray(Image.open(run / f'{r["image_id"]}.png').convert('RGB'), dtype=np.float32) / 255
                hr = load_hr(Path('data/DIV2K'), 'valid', r['image_id'], sr.shape[:2])
                s = evaluate(sr, hr, lpips_model)
                row = {'run': str(run), 'image_id': r['image_id']}
                for k in BOUNDS:
                    row[f'{k}_csv'] = float(r[k])
                    row[f'{k}_png'] = s[k]
                    row[f'abs_delta_{k}'] = abs(float(r[k]) - s[k])
                row['flagged'] = any(row[f'abs_delta_{k}'] > b for k, b in BOUNDS.items())
                rows.append(row)
        print(f'{run}: {sum(1 for x in rows if x["run"] == str(run))} rows', flush=True)

with (OUT / 'rescore.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = {'rows_checked': len(rows), 'flagged_rows': [(r['run'], r['image_id']) for r in rows if r['flagged']],
           'bounds': BOUNDS,
           'max_abs_delta': {k: max(r[f'abs_delta_{k}'] for r in rows) for k in BOUNDS},
           'mean_abs_delta': {k: float(np.mean([r[f'abs_delta_{k}'] for r in rows])) for k in BOUNDS},
           'per_run': {run: {'rows': sum(r['run'] == run for r in rows),
                             'max_abs_delta_psnr': max(r['abs_delta_psnr'] for r in rows if r['run'] == run)}
                       for run in dict.fromkeys(r['run'] for r in rows)}}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
