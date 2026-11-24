"""Quick CPU checks on tiny synthetic images: python -m unittest discover tests"""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from data import add_noise, load_lr
import run


def write_fake_div2k(root, image_id='0801', lr_size=(8, 10)):
    rng = np.random.default_rng(0)
    h, w = lr_size
    for folder, size, name in [('DIV2K_valid_LR_x8', (h, w), f'{image_id}x8.png'),
                               ('DIV2K_valid_HR', (8 * h, 8 * w), f'{image_id}.png')]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        pixels = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / folder / name)


class SmokeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_fake_div2k(self.root / 'DIV2K')

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_method_runs(self):
        for method in ['bicubic', 'dip', 'siren']:
            for scale, condition in [(8, 'clean'), (8, 'high'), (16, 'clean')]:
                out = self.root / f'{method}_{condition}_x{scale}'
                run.main(['--method', method, '--ids', '0801', '--scale', str(scale),
                          '--condition', condition, '--steps', '2', '--device', 'cpu',
                          '--data-root', str(self.root / 'DIV2K'), '--output', str(out)])
                with (out / 'metrics.csv').open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertTrue(np.isfinite([float(rows[0][k]) for k in ('psnr', 'ssim', 'lpips')]).all())
                sr = np.asarray(Image.open(out / '0801.png'))
                self.assertEqual(sr.shape[:2], (64, 80))  # x8: 8x10 LR; x16: 4x5 LR

    def test_x16_input_size(self):
        lr = load_lr(self.root / 'DIV2K', 'valid', '0801', scale=16)
        self.assertEqual(lr.shape, (4, 5, 3))

    def test_noise_is_reproducible_and_clipped(self):
        lr = np.full((8, 8, 3), 0.5, dtype=np.float32)
        a = add_noise(lr, '0801', 'high')
        b = add_noise(lr, '0801', 'high')
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, add_noise(lr, '0802', 'high')))
        self.assertTrue(0 <= a.min() and a.max() <= 1)
        np.testing.assert_array_equal(add_noise(lr, '0801', 'clean'), lr)


if __name__ == '__main__':
    unittest.main()
