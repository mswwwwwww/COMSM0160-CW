"""Compare the paired tests on the first 30 images with the same tests on all 100 (read only).

Needs the output of analysis/paired_stats.py for 30 and for 100 images. Writes
robustness_30_vs_100.csv (every test whose Holm decision or direction changed) and
robustness_30_vs_100.json (counts) to results/report_2001bb9_n100.

    PYTHONPATH=. .venv/bin/python analysis/robustness_30_vs_100.py
"""
import csv
import json
from pathlib import Path

OUT = Path('results/report_2001bb9_n100')


def load(path):
    with open(path) as f:
        return {(r['family'], r['a'], r['b'], r['condition_a'], r['condition_b'], r['metric']): r
                for r in csv.DictReader(f)}


def sig(r):
    return float(r['p_holm']) < 0.05


def sign(r):
    return float(r['median_diff_a_minus_b']) > 0


old = load('results/paired_stats_2001bb9/paired_tests.csv')
new = load('results/paired_stats_2001bb9_n100/paired_tests.csv')
assert old.keys() == new.keys()
rows = []
for k in old:
    o, n = old[k], new[k]
    if sig(o) != sig(n) or sign(o) != sign(n):
        rows.append({'family': k[0], 'a': k[1], 'b': k[2], 'condition_a': k[3], 'condition_b': k[4], 'metric': k[5],
                     'wins_a_b_30': f"{o['a_better']}:{o['b_better']}", 'p_holm_30': o['p_holm'],
                     'wins_a_b_100': f"{n['a_better']}:{n['b_better']}", 'p_holm_100': n['p_holm'],
                     'direction_changed': sign(o) != sign(n)})
with (OUT / 'robustness_30_vs_100.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
counts = {'tests': len(new), 'significant_30': sum(map(sig, old.values())),
          'significant_100': sum(map(sig, new.values())),
          'significant_to_not': sum(sig(old[k]) and not sig(new[k]) for k in new),
          'not_to_significant': sum(not sig(old[k]) and sig(new[k]) for k in new),
          'direction_changed': sum(sign(old[k]) != sign(new[k]) for k in new)}
(OUT / 'robustness_30_vs_100.json').write_text(json.dumps(counts, indent=1))
print(json.dumps(counts, indent=1))
for r in rows:
    print(r)
