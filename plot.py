"""Summarise results/*/metrics.csv into one table and draw zoomed-crop comparison figures.

    python plot.py table --images 30
    python plot.py crops --id 0801 --box 600 400 200 200 --runs bicubic_clean_x8 dip_clean_x8 siren_clean_x8
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data import load_hr, read_rgb

RESULTS = Path('results')


def table(n_images):
    ids = Path('test_ids.txt').read_text().split()[:n_images]
    frames = []
    for csv_file in sorted(RESULTS.glob('*/metrics.csv')):
        df = pd.read_csv(csv_file, dtype={'image_id': str})
        df['run'] = csv_file.parent.name
        frames.append(df[df['image_id'].isin(ids)])
    data = pd.concat(frames)
    columns = {'images': ('image_id', 'count')}
    for metric in ['psnr', 'ssim', 'lpips', 'runtime_s']:
        columns[metric] = (metric, 'mean')
        columns[metric + '_std'] = (metric, 'std')
    summary = data.groupby('run').agg(**columns)
    # A run with fewer images than requested is incomplete; the 'images' column shows it.
    summary.to_csv(RESULTS / f'summary_{n_images}.csv')
    print(summary.round(4).to_string())


def crops(image_id, box, runs, data_root, split):
    x, y, w, h = box
    first = read_rgb(RESULTS / runs[0] / f'{image_id}.png')
    panels = [('HR', load_hr(data_root, split, image_id, first.shape[:2]))]
    panels += [(run, read_rgb(RESULTS / run / f'{image_id}.png')) for run in runs]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.3))
    for ax, (name, img) in zip(axes, panels):
        ax.imshow(img[y:y + h, x:x + w])
        ax.set_title(name, fontsize=9)
        ax.axis('off')
    fig.tight_layout()
    path = RESULTS / f'crops_{image_id}.png'
    fig.savefig(path, dpi=200)
    print('saved', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['table', 'crops'])
    parser.add_argument('--images', type=int, default=30, help='table: use the first N images of test_ids.txt')
    parser.add_argument('--id')
    parser.add_argument('--box', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'))
    parser.add_argument('--runs', nargs='+')
    parser.add_argument('--data-root', type=Path, default=Path('data/DIV2K'))
    parser.add_argument('--split', default='valid')
    args = parser.parse_args()
    if args.mode == 'table':
        table(args.images)
    else:
        crops(args.id, args.box, args.runs, args.data_root, args.split)


if __name__ == '__main__':
    main()
