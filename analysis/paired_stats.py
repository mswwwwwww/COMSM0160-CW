"""Paired comparison of the methods: per-image wins, median differences, two-sided Wilcoxon signed-rank
tests and Holm correction within three families (72 method comparisons, 36 degradation comparisons and
3 for the SwinIR cascade ablation). Reads each run's metrics.csv and config.json; writes paired_tests.csv
and summary.json to the output directory.

Run from the project root, after the runs exist under results/ (see the README):
    .venv/bin/python analysis/paired_stats.py 100    # final results, all 100 validation images
    .venv/bin/python analysis/paired_stats.py 30     # first batch, first 30 images
"""
import sys
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

N=int(sys.argv[1]) if len(sys.argv) > 1 else 100
if N==100:
    OUT=Path('results/paired_stats_2001bb9_n100')
    MAC=Path('results/mac_2001bb9_n100')
    POD_SIREN=Path('results/pod_2001bb9_n100/results')
    POD_DIP=Path('results/pod_2001bb9_n100/results')
elif N==30:
    OUT=Path('results/paired_stats_2001bb9')
    MAC=Path('results/mac_2001bb9_PENDING_CROSS_DEVICE_VALIDATION')
    POD_SIREN=Path('results/pod_2001bb9_siren/results')
    POD_DIP=Path('results/pod_2001bb9_dip/results')
else:
    raise SystemExit('usage: paired_stats.py [30|100]')
CONDITIONS={'clean_x8': ('clean', 8), 'low_x8': ('low', 8), 'high_x8': ('high', 8), 'clean_x16': ('clean', 16)}
RUNS={
    **{('bicubic', c): MAC / f'main/bicubic_{c}' for c in CONDITIONS},
    **{('swinir', c): MAC / f'main/swinir_{c}' for c in CONDITIONS if c!='clean_x16'},
    ('swinir', 'clean_x16'): MAC / 'main/swinir_clean_x16_2-8',
    ('swinir_4-4', 'clean_x16'): MAC / 'ablation/swinir_clean_x16_4-4',
    **{('siren', c): POD_SIREN / f'siren_{c}' for c in CONDITIONS},
    **{('dip', c): POD_DIP / f'dip_{c}' for c in CONDITIONS},
}
METHODS=['bicubic', 'dip', 'siren', 'swinir']
METRICS={'psnr': 1, 'ssim': 1, 'lpips': -1}
IDS=Path('test_ids.txt').read_text().split()[:N]


def load(method, cond):
    run=RUNS[(method, cond)]
    if not (run / 'metrics.csv').is_file():
        return None
    config=json.loads((run / 'config.json').read_text())
    condition, scale=CONDITIONS[cond]
    expected={'method': method.split('_')[0], 'condition': condition, 'scale': scale, 'seed': 0, 'noise_seed': 123}
    wrong={k: config.get(k) for k, v in expected.items() if config.get(k)!=v}
    if method.startswith('swinir') and scale==16:
        cascade=method.split('_')[1] if '_' in method else '2-8'
        if config.get('swinir_cascade')!=cascade:
            wrong['swinir_cascade']=config.get('swinir_cascade')
    if wrong:
        raise SystemExit(f'{run}: config differs from the expected run: {wrong}')
    with (run / 'metrics.csv').open() as f:
        rows={r['image_id']: r for r in csv.DictReader(f)}
    if sorted(rows)!=sorted(IDS):
        raise SystemExit(f'{run}: image IDs are not the first {N} test IDs')
    values={m: np.array([float(rows[i][m]) for i in IDS]) for m in METRICS}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise SystemExit(f'{run}: non-finite metric')
    return values


def compare(family, label_a, label_b, cond_a, cond_b, a, b):
    out=[]
    for m, sign in METRICS.items():
        d=a[m] - b[m]
        better=sign * d
        test=wilcoxon(a[m], b[m], alternative='two-sided')
        out.append({'family': family, 'a': label_a, 'b': label_b, 'condition_a': cond_a, 'condition_b': cond_b,
                    'metric': m, 'n': len(d), 'mean_a': a[m].mean(), 'mean_b': b[m].mean(),
                    'median_diff_a_minus_b': float(np.median(d)), 'a_better': int((better > 0).sum()),
                    'b_better': int((better < 0).sum()), 'ties': int((better==0).sum()),
                    'wilcoxon_statistic': float(test.statistic), 'p': float(test.pvalue)})
    return out


def holm(rows):
    for family in {r['family'] for r in rows}:
        group=sorted((r for r in rows if r['family']==family), key=lambda r: r['p'])
        k, running=len(group), 0.0
        for rank, r in enumerate(group):
            running=max(running, min(1.0, (k - rank) * r['p']))
            r['p_holm']=running
            r['tests_in_family']=k


data={key: load(*key) for key in RUNS}
missing=[f'{m} {c}' for (m, c), v in data.items() if v is None]
rows=[]
for cond in CONDITIONS:
    for a, b in combinations(METHODS, 2):
        if data[(a, cond)] is not None and data[(b, cond)] is not None:
            rows+=compare('methods', a, b, cond, cond, data[(a, cond)], data[(b, cond)])
for method in METHODS:
    for ca, cb in (('clean_x8', 'low_x8'), ('clean_x8', 'high_x8'), ('clean_x8', 'clean_x16')):
        if data[(method, ca)] is not None and data[(method, cb)] is not None:
            rows+=compare('degradation', method, method, ca, cb, data[(method, ca)], data[(method, cb)])
if data[('swinir', 'clean_x16')] is not None and data[('swinir_4-4', 'clean_x16')] is not None:
    rows+=compare('ablation', 'swinir_2-8', 'swinir_4-4', 'clean_x16', 'clean_x16',
                    data[('swinir', 'clean_x16')], data[('swinir_4-4', 'clean_x16')])
holm(rows)

with (OUT / 'paired_tests.csv').open('w', newline='') as f:
    writer=csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary={
    'images': IDS,
    'runs': {f'{m} {c}': str(p) for (m, c), p in RUNS.items()},
    'missing_runs': missing,
    'complete': not missing,
    'tests_per_family': {f: sum(r['family']==f for r in rows) for f in ('methods', 'degradation', 'ablation')},
    'planned_tests_per_family': {'methods': 72, 'degradation': 36, 'ablation': 3},
    'significant_holm_0.05': sum(r['p_holm'] < 0.05 for r in rows),
}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k not in ('images', 'runs')}, indent=1))
