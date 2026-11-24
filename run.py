"""Run one SR method on DIV2K images and save the SR outputs and metrics.

Example:
    python run.py --method dip --ids 0801 0806 --condition low --scale 8
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from data import NOISE_SIGMA, load_hr, load_lr
from methods import METHODS
from metrics import evaluate, load_lpips


def save_png(path, img):
    Image.fromarray(np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--ids', nargs='+', required=True, help='DIV2K image IDs, e.g. 0801 0806')
    parser.add_argument('--split', choices=['train', 'valid'], default='valid')
    parser.add_argument('--scale', type=int, choices=[8, 16], default=8)
    parser.add_argument('--condition', choices=NOISE_SIGMA, default='clean')
    parser.add_argument('--noise-seed', type=int, default=123)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, help='optimisation steps (default: 500 for DIP, 2000 for SIREN)')
    parser.add_argument('--data-root', type=Path, default=Path('data/DIV2K'))
    parser.add_argument('--output', type=Path, help='default: results/<method>_<condition>_x<scale>')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    out = args.output or Path(f'results/{args.method}_{args.condition}_x{args.scale}')
    out.mkdir(parents=True, exist_ok=True)
    options = {'seed': args.seed}
    if args.steps:
        options['steps'] = args.steps
    lpips_model = load_lpips(args.device)

    for image_id in args.ids:
        print(f'[{args.method}] {image_id} {args.condition} x{args.scale}', flush=True)
        lr = load_lr(args.data_root, args.split, image_id, args.scale, args.condition, args.noise_seed)
        start = time.perf_counter()
        sr, losses = METHODS[args.method](lr, args.scale, args.device, **options)
        runtime = time.perf_counter() - start
        hr = load_hr(args.data_root, args.split, image_id, sr.shape[:2])  # HR is only read for evaluation
        scores = evaluate(sr, hr, lpips_model)
        print('  ' + '  '.join(f'{k} {v:.4f}' for k, v in scores.items()), flush=True)

        save_png(out / f'{image_id}.png', sr)
        if losses:
            np.savetxt(out / f'{image_id}_loss.txt', losses)
        metrics_file = out / 'metrics.csv'
        row = {'image_id': image_id, **scores, 'runtime_s': round(runtime, 2)}
        new_file = not metrics_file.exists()
        with metrics_file.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row)
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config['torch'] = torch.__version__
    (out / 'config.json').write_text(json.dumps(config, indent=2))


if __name__ == '__main__':
    main()
