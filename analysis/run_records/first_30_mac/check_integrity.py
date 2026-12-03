"""Integrity check for the Mac formal runs. Reads results only; recomputes 0883 to confirm the saved PNGs.

    .venv/bin/python results/mac_2001bb9_PENDING_CROSS_DEVICE_VALIDATION/records/check_integrity.py <method>
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, '.')
from data import load_lr  # noqa: E402
from methods import METHODS, swinir_checkpoint, swinir_stages  # noqa: E402
from run import save_png  # noqa: E402

ROOT = Path('results/mac_2001bb9_PENDING_CROSS_DEVICE_VALIDATION')
IDS = Path('test_ids.txt').read_text().split()[:30]
HEADER = ['image_id', 'psnr', 'ssim', 'lpips', 'runtime_s']
method = sys.argv[1]

runs = {  # directory -> (scale, condition, cascade)
    'main/{m}_clean_x8': (8, 'clean', None), 'main/{m}_low_x8': (8, 'low', None),
    'main/{m}_high_x8': (8, 'high', None),
}
if method == 'swinir':
    runs['main/swinir_clean_x16_2-8'] = (16, 'clean', '2-8')
    runs['ablation/swinir_clean_x16_4-4'] = (16, 'clean', '4-4')
else:
    runs['main/{m}_clean_x16'] = (16, 'clean', None)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


report, combined = {}, []
for pattern, (scale, condition, cascade) in runs.items():
    name = pattern.format(m=method)
    d = ROOT / name
    problems = []
    if not d.is_dir():
        report[name] = {'status': 'MISSING', 'problems': ['directory missing']}
        continue
    config = json.loads((d / 'config.json').read_text())
    expected = dict(method=method, split='valid', scale=scale, condition=condition, noise_seed=123,
                    seed=0, steps=None, device='cpu')
    if cascade:
        expected['swinir_cascade'] = cascade
    for k, v in expected.items():
        if config.get(k) != v:
            problems.append(f'config {k}={config.get(k)!r}, expected {v!r}')
    if method == 'swinir':
        want = {swinir_checkpoint(f).name: sha(swinir_checkpoint(f))
                for f in swinir_stages(scale, cascade or '2-8')}
        if config.get('checkpoints') != want:
            problems.append('checkpoint hashes differ')

    with (d / 'metrics.csv').open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADER:
            problems.append(f'header {reader.fieldnames}')
        rows = list(reader)
    ids = [r['image_id'] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append(f'duplicate ids: {sorted({i for i in ids if ids.count(i) > 1})}')
    if set(ids) != set(IDS):
        problems.append(f'missing {sorted(set(IDS) - set(ids))}, extra {sorted(set(ids) - set(IDS))}')
    for r in rows:
        values = [float(r[k]) for k in ('psnr', 'ssim', 'lpips', 'runtime_s')]
        if not all(math.isfinite(v) for v in values) or values[3] < 0:
            problems.append(f'{r["image_id"]}: non-finite or negative value')
        combined.append(dict(method=method, scale=scale, condition=condition, cascade=cascade or '',
                             run=name, **r))

    for i in IDS:
        png = d / f'{i}.png'
        if not png.is_file():
            problems.append(f'{i}.png missing')
            continue
        with Image.open(png) as img:
            img.load()
            mode, size = img.mode, img.size
        h, w = Image.open(f'data/DIV2K/DIV2K_valid_LR_x8/{i}x8.png').size[::-1]
        if scale == 16:
            h, w = h // 2, w // 2
        if mode != 'RGB' or size != (scale * w, scale * h):
            problems.append(f'{i}.png mode {mode} size {size}, expected {(scale * w, scale * h)}')
    extra = sorted(p.name for p in d.iterdir()
                   if p.name not in {'config.json', 'metrics.csv'} | {f'{i}.png' for i in IDS})
    if extra:
        problems.append(f'unexpected files: {extra}')

    # Recompute 0883 and compare with the saved PNG byte for byte (no extra processing).
    lr = load_lr(Path('data/DIV2K'), 'valid', '0883', scale, condition, 123)
    options = {'cascade': cascade} if cascade else {}
    sr, _ = METHODS[method](lr, scale, 'cpu', seed=0, **options)
    tmp = ROOT / 'records' / '_recompute.png'
    save_png(tmp, sr)
    same = np.array_equal(np.asarray(Image.open(tmp)), np.asarray(Image.open(d / '0883.png')))
    tmp.unlink()
    if not same:
        problems.append('0883 recompute differs from saved PNG')

    report[name] = {'status': 'OK' if not problems else 'PROBLEMS', 'rows': len(rows),
                    'unique_ids': len(set(ids)), 'pngs': sum((d / f'{i}.png').is_file() for i in IDS),
                    'recompute_0883_identical': same, 'problems': problems}

src_before = json.loads((ROOT / 'records/source_sha256_before.json').read_text())
src_changed = [f for f, h in src_before.items() if sha(f) != h]
data_before = json.loads((ROOT / 'records/data_sha256_before.json').read_text())
data_changed = [f for f, h in data_before.items() if sha(f) != h]
result = {'method': method, 'runs': report, 'source_files_changed': src_changed,
          'data_files_changed': data_changed, 'status': 'PENDING_CROSS_DEVICE_VALIDATION'}
(ROOT / f'records/integrity_{method}.json').write_text(json.dumps(result, indent=1))
with (ROOT / f'records/combined_{method}.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(combined[0]))
    writer.writeheader()
    writer.writerows(combined)
print(json.dumps(result, indent=1))
