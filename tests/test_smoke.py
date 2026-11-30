"""Quick CPU checks on tiny synthetic images: python -m unittest discover tests"""
import csv
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from data import add_noise, load_hr, load_lr, to_numpy, to_tensor
from methods import METHODS
import methods
from metrics import evaluate, load_lpips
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

    def test_resume_adds_only_missing_images(self):
        write_fake_div2k(self.root / 'DIV2K', image_id='0802')
        out = self.root / 'bicubic_resume'
        args = ['--method', 'bicubic', '--device', 'cpu', '--data-root', str(self.root / 'DIV2K'),
                '--output', str(out)]
        run.main(args + ['--ids', '0801'])
        first = (out / '0801.png').stat().st_mtime_ns
        run.main(args + ['--ids', '0801', '0802', '--resume'])
        with (out / 'metrics.csv').open() as f:
            self.assertEqual([row['image_id'] for row in csv.DictReader(f)], ['0801', '0802'])
        self.assertEqual((out / '0801.png').stat().st_mtime_ns, first)

    def test_resume_refuses_different_settings(self):
        out = self.root / 'bicubic_low'
        args = ['--method', 'bicubic', '--ids', '0801', '--condition', 'low', '--device', 'cpu',
                '--data-root', str(self.root / 'DIV2K'), '--output', str(out)]
        run.main(args)
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            run.main(args + ['--noise-seed', '7', '--resume'])
        self.assertIn('noise_seed', err.getvalue())

    def test_test_ids_file(self):
        ids = Path('test_ids.txt').read_text().split()
        expected = [f'{i:04d}' for i in np.random.default_rng(0).permutation(np.arange(801, 901))]
        self.assertEqual(ids, expected)

    def test_x16_input_size(self):
        lr = load_lr(self.root / 'DIV2K', 'valid', '0801', scale=16)
        self.assertEqual(lr.shape, (4, 5, 3))
        self.assertEqual(lr.dtype, np.float32)
        np.testing.assert_array_equal(lr * 255, np.rint(lr * 255))  # 8-bit values

    def test_noise_is_reproducible_and_clipped(self):
        lr = np.full((8, 8, 3), 0.5, dtype=np.float32)
        a = add_noise(lr, '0801', 'high')
        b = add_noise(lr, '0801', 'high')
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, add_noise(lr, '0802', 'high')))
        self.assertTrue(0 <= a.min() and a.max() <= 1)
        np.testing.assert_array_equal(add_noise(lr, '0801', 'clean'), lr)


def official_pad(lr):
    h, w = lr.shape[:2]
    rows = np.r_[np.arange(h), np.arange(h)[::-1]][:(h // 8 + 1) * 8]
    cols = np.r_[np.arange(w), np.arange(w)[::-1]][:(w // 8 + 1) * 8]
    return to_tensor(lr[rows[:, None], cols[None, :]])


@unittest.skipUnless(all(methods.swinir_checkpoint(s).is_file() for s in (2, 4, 8)),
                     'Download the official x2/x4/x8 checkpoints as described in README.md')
class SwinIRTest(unittest.TestCase):
    def test_strict_loading(self):
        net = methods.load_swinir(8, 'cpu')
        self.assertFalse(net.training)
        state = dict(net.state_dict())
        del state['conv_first.weight']
        with patch('methods.torch.load', return_value={'params': state}):
            with self.assertRaisesRegex(RuntimeError, 'Missing key'):
                methods.load_swinir.__wrapped__(8, 'cpu')

    def test_padding_and_output_size(self):
        net = methods.load_swinir(8, 'cpu')
        rng = np.random.default_rng(7)
        for h, w in ((8, 8), (9, 11)):
            with self.subTest(size=(h, w)):
                lr = rng.random((h, w, 3), dtype=np.float32)
                sr, losses = methods.swinir(lr, 8, 'cpu')
                self.assertEqual(sr.shape, (8 * h, 8 * w, 3))
                self.assertEqual(losses, [])
                with torch.no_grad():
                    reference = net(official_pad(lr))[..., :8 * h, :8 * w].clamp(0, 1)
                np.testing.assert_array_equal(sr, to_numpy(reference))

    def test_cascades_match_manual_stages(self):
        lr = np.random.default_rng(12).random((4, 5, 3), dtype=np.float32)
        for cascade, factors in [('2-8', (2, 8)), ('4-4', (4, 4))]:
            with self.subTest(cascade=cascade):
                x = lr
                for factor in factors:
                    h, w = x.shape[:2]
                    with torch.no_grad():
                        out = methods.load_swinir(factor, 'cpu')(official_pad(x))
                    x = to_numpy(out[..., :factor * h, :factor * w].clamp(0, 1))
                sr, _ = methods.swinir(lr, 16, 'cpu', cascade=cascade)
                self.assertEqual(sr.shape, (64, 80, 3))
                np.testing.assert_array_equal(sr, x)

    def test_runner_scores_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fake_div2k(root / 'DIV2K')
            out = root / 'output'
            args = ['--method', 'swinir', '--ids', '0801', '--device', 'cpu',
                    '--data-root', str(root / 'DIV2K'), '--output', str(out)]
            run.main(args)
            with (out / 'metrics.csv').open() as f:
                row = next(csv.DictReader(f))
            sr, _ = methods.swinir(load_lr(root / 'DIV2K', 'valid', '0801'), 8, 'cpu')
            scores = evaluate(sr, load_hr(root / 'DIV2K', 'valid', '0801', sr.shape[:2]), load_lpips('cpu'))
            for key in ('psnr', 'ssim', 'lpips'):
                self.assertAlmostEqual(float(row[key]), scores[key], places=7)
            config = json.loads((out / 'config.json').read_text())
            self.assertEqual(list(config['checkpoints']), [methods.swinir_checkpoint(8).name])
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.main(args)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_all_methods_get_the_same_observation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fake_div2k(root / 'DIV2K', lr_size=(9, 11))
            for scale, condition in [(8, 'low'), (8, 'high'), (16, 'clean')]:
                observations = []
                for method in ['dip', 'siren', 'swinir']:
                    original = METHODS[method]

                    def capture(lr, *args, **kwargs):
                        observations.append(lr.copy())
                        return original(lr, *args, **kwargs)

                    with patch.dict(METHODS, {method: capture}):
                        run.main(['--method', method, '--ids', '0801', '--device', 'cpu', '--steps', '2',
                                  '--scale', str(scale), '--condition', condition,
                                  '--data-root', str(root / 'DIV2K'),
                                  '--output', str(root / f'{method}_{condition}_{scale}')])
                for observation in observations[1:]:
                    np.testing.assert_array_equal(observation, observations[0])


if __name__ == '__main__':
    unittest.main()
