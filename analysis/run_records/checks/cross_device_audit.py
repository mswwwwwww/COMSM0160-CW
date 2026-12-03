"""Cross-device input audit, Mac (PyTorch 2.15, arm64) vs RunPod A40 pod (PyTorch 2.8, x86_64), commit 2001bb9.

Reads the pod arrays in evidence/ and recomputes the Mac inputs; writes audit.json, differences.csv
and metric_impact.csv next to this file. Run from the project root:
    .venv/bin/python results/cross_device_audit_2001bb9/audit.py
"""
import csv
import json
from pathlib import Path

import numpy as np

from data import downscale_x2, load_hr, load_lr, read_rgb, to_numpy, to_tensor
from methods import bicubic, swinir
from metrics import evaluate, load_lpips

A = Path('results/cross_device_audit_2001bb9')
E = A / 'evidence'
ids = Path('test_ids.txt').read_text().split()
first30 = set(ids[:30])
lists = lambda p: dict(((l.split()[0], *l.split()[1:-1]) if len(l.split()) > 2 else l.split()[0], l.split()[-1])  # noqa: E731
                       for l in Path(p).read_text().splitlines())

# 1. Hash-level comparison, to make sure nothing new appeared since the preflight
x16_mac, x16_pod = lists(E / 'mac_x16_input_sha256.txt'), lists(E / 'pod_x16_input_sha256_pod.txt')
x8_mac, x8_pod = lists(E / 'mac_x8_input_sha256.txt'), lists(E / 'pod_x8_input_sha256_pod.txt')
x16_diff = [i for i in ids if x16_mac[i] != x16_pod[i]]
x8_diff = [k for k in x8_mac if x8_mac[k] != x8_pod[k]]
known_x16 = {'0814', '0882', '0898', '0820', '0872', '0840', '0866', '0867', '0836', '0888', '0822', '0847',
             '0878', '0896'}
known_x8 = {('0828', 'low'), ('0828', 'high'), ('0805', 'high'), ('0871', 'high'), ('0840', 'high'),
            ('0875', 'high'), ('0829', 'low'), ('0829', 'high')}
x8_clean_diff = [k for k in x8_diff if k[1] == 'clean']

# 2. Value-level comparison
rows = []
pod16 = np.load(E / 'x16_arrays_pod.npz')
raw_total = raw_changed = values16 = 0
raw_max = 0.0
for i in ids:
    raw = to_numpy(downscale_x2(to_tensor(read_rgb(f'data/DIV2K/DIV2K_valid_LR_x8/{i}x8.png'))))
    d = np.abs(raw - pod16[f'raw_{i}'])
    raw_total += d.size
    raw_changed += int((d > 0).sum())
    raw_max = max(raw_max, float(d.max()))
    mac, pod = load_lr('data/DIV2K', 'valid', i, 16), pod16[f'q_{i}']
    values16 += mac.size
    for y, x, c in zip(*np.nonzero(mac != pod)):
        rows.append(dict(input='x16_clean', image_id=i, row=int(y), col=int(x), channel='RGB'[c],
                         mac_value=float(mac[y, x, c]), pod_value=float(pod[y, x, c]),
                         mac_level=int(round(mac[y, x, c] * 255)), pod_level=int(round(pod[y, x, c] * 255)),
                         mac_before_rounding=float(raw[y, x, c] * 255),
                         pod_before_rounding=float(pod16[f'raw_{i}'][y, x, c] * 255),
                         abs_diff=float(abs(mac[y, x, c] - pod[y, x, c])), in_first_30=i in first30))
pod8 = np.load(E / 'x8_noisy_diff_arrays_pod.npz')
values8 = 0
for key in pod8.files:
    i, cond = key.split('_')
    mac, pod = load_lr('data/DIV2K', 'valid', i, 8, cond, 123), pod8[key]
    values8 += mac.size
    for y, x, c in zip(*np.nonzero(mac != pod)):
        rows.append(dict(input=f'x8_{cond}', image_id=i, row=int(y), col=int(x), channel='RGB'[c],
                         mac_value=float(mac[y, x, c]), pod_value=float(pod[y, x, c]),
                         mac_level='', pod_level='', mac_before_rounding='', pod_before_rounding='',
                         abs_diff=float(abs(mac[y, x, c] - pod[y, x, c])), in_first_30=i in first30))
with (A / 'differences.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

# 3. Metric impact: score Bicubic and SwinIR on the Mac with the Mac input and with the pod input
lpips_model = load_lpips('cpu')
impact = []
cases = [(i, 16, 'clean') for i in x16_diff] + [(i, 8, c) for i, c in sorted(known_x8)]
for i, scale, cond in cases:
    if scale == 16:
        mac_in, pod_in = load_lr('data/DIV2K', 'valid', i, 16), pod16[f'q_{i}']
    else:
        mac_in, pod_in = load_lr('data/DIV2K', 'valid', i, 8, cond, 123), pod8[f'{i}_{cond}']
    methods = [('bicubic', bicubic)] + ([('swinir', swinir)] if i in first30 else [])
    for name, fn in methods:
        scores = []
        for lr in (mac_in, pod_in):
            sr, _ = fn(lr, scale, 'cpu')
            scores.append(evaluate(sr, load_hr('data/DIV2K', 'valid', i, sr.shape[:2]), lpips_model))
        impact.append(dict(method=name, image_id=i, scale=scale, condition=cond, in_first_30=i in first30,
                           **{f'{k}_mac_input': scores[0][k] for k in ('psnr', 'ssim', 'lpips')},
                           **{f'{k}_pod_input': scores[1][k] for k in ('psnr', 'ssim', 'lpips')},
                           **{f'abs_delta_{k}': abs(scores[0][k] - scores[1][k]) for k in ('psnr', 'ssim', 'lpips')}))
with (A / 'metric_impact.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(impact[0]))
    writer.writeheader()
    writer.writerows(impact)

r16 = [r for r in rows if r['input'] == 'x16_clean']
r8 = [r for r in rows if r['input'] != 'x16_clean']
audit = {
    'mac': 'Apple M2 Pro, macOS arm64, PyTorch 2.15.0, NumPy 2.5.4',
    'pod': 'RunPod A40 pod ye8u4g3hc2vj6u, x86_64, PyTorch 2.8.0+cu128, NumPy 2.5.4',
    'commit': '2001bb927e786203de1f934f1a459fc4709f221a',
    'raw_files_identical': '200/200 (HR + LR x8, SHA-256)',
    'hash_level': {
        'x16_clean_identical': f'{100 - len(x16_diff)}/100', 'x16_clean_differing_ids': x16_diff,
        'x8_identical': f'{300 - len(x8_diff)}/300', 'x8_clean_differing': len(x8_clean_diff),
        'x8_differing': [f'{i} {c}' for i, c in x8_diff],
        'new_differences_beyond_preflight': sorted(set(x16_diff) - known_x16) + [
            f'{i} {c}' for i, c in sorted(set(x8_diff) - known_x8)],
    },
    'x16_clean': {'values_compared': values16, 'values_differing': len(r16),
                  'affected_fraction': len(r16) / values16,
                  'max_abs_error': max(r['abs_diff'] for r in r16),
                  'all_differences_are_one_8bit_level': all(abs(r['mac_level'] - r['pod_level']) == 1 for r in r16),
                  'float_values_differing_before_rounding': raw_changed, 'float_values_before_rounding': raw_total,
                  'max_abs_error_before_rounding': raw_max},
    'x8_noisy': {'inputs_compared': len(pod8.files), 'values_compared': values8, 'values_differing': len(r8),
                 'affected_fraction': len(r8) / values8, 'max_abs_error': max(r['abs_diff'] for r in r8)},
    'metric_impact': {k: max(r[k] for r in impact) for k in ('abs_delta_psnr', 'abs_delta_ssim', 'abs_delta_lpips')},
    'metric_impact_first_30': {k: max(r[k] for r in impact if r['in_first_30'])
                               for k in ('abs_delta_psnr', 'abs_delta_ssim', 'abs_delta_lpips')},
    'note': 'Same code, data, degradation and seeds on both machines; the differences come from floating-point '
            'arithmetic (bicubic interpolation in PyTorch, Gaussian sampling in NumPy) on different platforms.',
}
(A / 'audit.json').write_text(json.dumps(audit, indent=1))
print(json.dumps(audit, indent=1))
