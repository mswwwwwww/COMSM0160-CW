"""PSNR, SSIM and LPIPS on RGB images in [0, 1]."""
import lpips
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from data import to_tensor


def load_lpips(device):
    return lpips.LPIPS(net='alex', verbose=False).to(device).eval()


def evaluate(sr, hr, lpips_model):
    if sr.shape != hr.shape:
        raise ValueError(f'shape mismatch: SR {sr.shape} vs HR {hr.shape}')
    sr = np.clip(sr, 0, 1).astype(np.float32)
    psnr = peak_signal_noise_ratio(hr, sr, data_range=1.0)
    # Gaussian 11x11 window (sigma 1.5) as in the original SSIM paper
    ssim = structural_similarity(hr, sr, data_range=1.0, channel_axis=-1,
                                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    device = next(lpips_model.parameters()).device
    with torch.no_grad():
        dist = lpips_model(to_tensor(sr).to(device), to_tensor(hr).to(device), normalize=True)
    return {'psnr': float(psnr), 'ssim': float(ssim), 'lpips': dist.item()}
