"""Integrity check for pod runs (read only apart from records/integrity_<method>.json and combined_<method>.csv).

    python ops/check_results.py <siren|dip> <number of images>
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import Image

method, n = sys.argv[1], int(sys.argv[2])
steps = {'siren': 2000, 'dip': 500}[method]
ids = Path('test_ids.txt').read_text().split()[:n]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
runs = {f'results/{method}_clean_x8': (8, 'clean'), f'results/{method}_low_x8': (8, 'low'),
        f'results/{method}_high_x8': (8, 'high'), f'results/{method}_clean_x16': (16, 'clean')}
report, combined = {}, []
for name, (scale, condition) in runs.items():
    d = Path(name)
    problems = []
    if not d.is_dir():
        report[name] = {'status': 'MISSING'}
        continue
    config = json.loads((d / 'config.json').read_text())
    expected = dict(method=method, split='valid', scale=scale, condition=condition, noise_seed=123, seed=0,
                    steps=None, device='cuda', data_root='data/DIV2K', output=None)
    problems += [f'config {k}={config.get(k)!r}' for k, v in expected.items() if config.get(k) != v]
    with (d / 'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    got = [r['image_id'] for r in rows]
    if len(got) != len(set(got)):
        problems.append('duplicate ids')
    if set(got) != set(ids):
        problems.append(f'missing {sorted(set(ids) - set(got))} extra {sorted(set(got) - set(ids))}')
    for r in rows:
        values = [float(r[k]) for k in ('psnr', 'ssim', 'lpips', 'runtime_s')]
        if not all(math.isfinite(v) for v in values):
            problems.append(f'{r["image_id"]} non-finite metric')
        combined.append(dict(method=method, scale=scale, condition=condition, run=name, **r))
    for i in ids:
        png, loss = d / f'{i}.png', d / f'{i}_loss.txt'
        if not png.is_file() or not loss.is_file():
            problems.append(f'{i}: png or loss missing')
            continue
        with Image.open(png) as img:
            img.load()
            size = img.size
        w, h = Image.open(f'data/DIV2K/DIV2K_valid_LR_x8/{i}x8.png').size
        if scale == 16:
            w, h = w // 2, h // 2
        if size != (scale * w, scale * h):
            problems.append(f'{i}.png size {size}')
        values = [float(x) for x in loss.read_text().split()]
        if len(values) != steps or not all(math.isfinite(v) for v in values):
            problems.append(f'{i}_loss.txt has {len(values)} values or non-finite')
    report[name] = {'status': 'OK' if not problems else 'PROBLEMS', 'rows': len(rows),
                    'unique_ids': len(set(got)), 'problems': problems}

source = json.loads(Path('ops/source_sha256.json').read_text())
data = json.loads(Path('records/data_sha256_before.json').read_text())
result = {'method': method, 'images': n, 'runs': report,
          'source_changed': [f for f, h in source.items() if sha(f) != h],
          'data_changed': [f for f, h in data.items() if sha(f) != h]}
result['passed'] = all(r['status'] == 'OK' for r in report.values()) and not result['source_changed'] \
    and not result['data_changed']
Path(f'records/integrity_{method}.json').write_text(json.dumps(result, indent=1))
if combined:
    with open(f'records/combined_{method}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
print(json.dumps(result, indent=1))
sys.exit(0 if result['passed'] else 1)
