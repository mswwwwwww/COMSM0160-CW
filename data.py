"""DIV2K loading and the degradations used in the experiments (x16 downscaling, Gaussian noise)."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

NOISE_SIGMA = {'clean': 0.0, 'low': 0.01, 'high': 0.05}


def read_rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0


def to_tensor(img):
    """HWC numpy -> 1CHW tensor."""
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0)


def to_numpy(x):
    """1CHW tensor -> HWC numpy."""
    return x[0].permute(1, 2, 0).detach().cpu().numpy()


def bicubic_resize(x, size):
    return F.interpolate(x, size=size, mode='bicubic', align_corners=False, antialias=True)


def downscale_x2(x):
    """Drop the last row/column if odd, then bicubic x2 downscaling clipped to [0, 1]."""
    h, w = x.shape[-2:]
    x = x[..., :h - h % 2, :w - w % 2]
    return bicubic_resize(x, (h // 2, w // 2)).clamp(0, 1)


def add_noise(lr, image_id, condition, noise_seed=123):
    """Additive Gaussian noise; the seed depends only on the image, so every method sees the same noise."""
    sigma = NOISE_SIGMA[condition]
    if sigma == 0:
        return lr
    rng = np.random.default_rng(np.random.SeedSequence([noise_seed, int(image_id)]))
    noise = rng.standard_normal(lr.shape, dtype=np.float32) * np.float32(sigma)
    return np.clip(lr + noise, 0, 1)


def load_lr(root, split, image_id, scale=8, condition='clean', noise_seed=123):
    """Official x8 LR image; for x16 it is downscaled by a further factor of 2."""
    lr = read_rgb(Path(root) / f'DIV2K_{split}_LR_x8/{image_id}x8.png')
    if scale == 16:
        with torch.no_grad():
            lr = to_numpy(downscale_x2(to_tensor(lr)))
        # Stored as 8-bit like the official LR images. This also removes float differences
        # between PyTorch builds, so every machine gives the same x16 input.
        lr = (np.rint(lr * 255) / 255).astype(np.float32)
    return add_noise(lr, image_id, condition, noise_seed)


def load_hr(root, split, image_id, size):
    """HR image cropped from the top-left corner to the reconstruction size."""
    hr = read_rgb(Path(root) / f'DIV2K_{split}_HR/{image_id}.png')
    return hr[:size[0], :size[1]]
