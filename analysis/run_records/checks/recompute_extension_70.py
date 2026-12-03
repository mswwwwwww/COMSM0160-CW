"""Recomputation check for the 70 images added in the 100-image batch: rerun the method for every row of a run's metrics.csv, score the float output,
and require (1) the scores to equal the CSV exactly and (2) the 8-bit image to equal the saved PNG pixel for
pixel. Reads results only; writes recompute_<method>.json next to this file.

    PYTHONPATH=<git archive 2001bb9 snapshot> .venv/bin/python results/rescore_check_2001bb9_n100/recompute.py <bicubic|swinir>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from data import load_hr, load_lr
from methods import METHODS
from metrics import evaluate, load_lpips

ROOT = Path('results/mac_2001bb9_n100')
FIRST30 = set(Path('test_ids.txt').read_text().split()[:30])  # already checked in rescore_check_2001bb9
method = sys.argv[1]
lpips_model = load_lpips('cpu')
report = {}
for metrics_file in sorted(ROOT.glob(f'*/{method}_*/metrics.csv')):
    run = metrics_file.parent
    config = json.loads((run / 'config.json').read_text())
    options = {'cascade': config['swinir_cascade']} if 'swinir_cascade' in config else {}
    exact = pixels = 0
    problems = []
    with metrics_file.open() as f:
        rows = [r for r in csv.DictReader(f) if r['image_id'] not in FIRST30]
    for r in rows:
        i = r['image_id']
        lr = load_lr(Path('data/DIV2K'), 'valid', i, config['scale'], config['condition'], config['noise_seed'])
        sr, _ = METHODS[method](lr, config['scale'], 'cpu', seed=config['seed'], **options)
        s = evaluate(sr, load_hr(Path('data/DIV2K'), 'valid', i, sr.shape[:2]), lpips_model)
        if all(float(r[k]) == s[k] for k in ('psnr', 'ssim', 'lpips')):
            exact += 1
        else:
            problems.append({'image_id': i, **{k: (float(r[k]), s[k]) for k in ('psnr', 'ssim', 'lpips')}})
        png = np.asarray(Image.open(run / f'{i}.png'))
        if np.array_equal(png, np.rint(np.clip(sr, 0, 1) * 255).astype(np.uint8)):
            pixels += 1
        else:
            problems.append({'image_id': i, 'png': 'differs from recomputed output'})
    report[str(run.relative_to(ROOT))] = {'rows': len(rows), 'scores_exactly_equal': exact,
                                          'png_pixels_equal': pixels, 'problems': problems}
    print(run.name, report[str(run.relative_to(ROOT))], flush=True)
result = {'method': method, 'device': 'cpu', 'runs': report,
          'passed': all(v['scores_exactly_equal'] == v['png_pixels_equal'] == v['rows'] for v in report.values())}
Path(f'results/rescore_check_2001bb9_n100/recompute_{method}.json').write_text(json.dumps(result, indent=1))
print('passed', result['passed'])
