"""Run one SR method on DIV2K images and save the SR outputs and metrics.

Example:
    python run.py --method dip --ids 0801 0806 --condition low --scale 8
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from data import NOISE_SIGMA, load_hr, load_lr
from methods import METHODS, SWINIR_CASCADES, swinir_checkpoint, swinir_stages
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
    parser.add_argument('--swinir-cascade', choices=SWINIR_CASCADES, default='2-8',
                        help='SwinIR x16 only: 2-8 (primary) or 4-4 (ablation)')
    parser.add_argument('--resume', action='store_true',
                        help='add the missing images to an existing output directory with the same settings')
    args = parser.parse_args(argv)

    suffix = f'_{args.swinir_cascade}' if args.method == 'swinir' and args.scale == 16 else ''
    out = args.output or Path(f'results/{args.method}_{args.condition}_x{args.scale}{suffix}')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ('ids', 'resume')}  # the images are listed in metrics.csv
    config['torch'] = torch.__version__
    if not suffix:
        del config['swinir_cascade']
    if args.method == 'swinir':
        config['checkpoints'] = {}
        for factor in swinir_stages(args.scale, args.swinir_cascade):
            path = swinir_checkpoint(factor)
            with path.open('rb') as f:
                config['checkpoints'][path.name] = hashlib.file_digest(f, 'sha256').hexdigest()

    done = set()
    if out.exists():  # never mix two different runs in one metrics.csv
        if not args.resume:
            parser.error(f'Output already exists: {out}. Use --resume to add missing images, or choose a new --output.')
        saved = json.loads((out / 'config.json').read_text())
        # Paths and the PyTorch build may differ between machines; everything else must match.
        keys = (saved.keys() | config.keys()) - {'output', 'data_root', 'torch'}
        changed = sorted(k for k in keys if saved.get(k) != config.get(k))
        if changed:
            parser.error(f'Settings differ from {out / "config.json"}: {", ".join(changed)}')
        if (out / 'metrics.csv').exists():
            with (out / 'metrics.csv').open() as f:
                done = {row['image_id'] for row in csv.DictReader(f)}
    else:
        out.mkdir(parents=True)
        (out / 'config.json').write_text(json.dumps(config, indent=2))

    options = {'seed': args.seed}
    if args.steps:
        options['steps'] = args.steps
    if args.method == 'swinir':
        options['cascade'] = args.swinir_cascade
    lpips_model = load_lpips(args.device)

    for image_id in args.ids:
        if image_id in done:
            print(f'[{args.method}] {image_id} already in {out / "metrics.csv"}, skipped', flush=True)
            continue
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


if __name__ == '__main__':
    main()
