"""Super-resolution methods. Each takes an HWC LR image in [0, 1] and returns (SR image, loss history)."""
import torch
import torch.nn.functional as F

from data import bicubic_resize, downscale_x2, to_numpy, to_tensor
from models.dip.skip import skip
from models.siren import Siren, get_mgrid


def bicubic(lr, scale, device, **_):
    h, w = lr.shape[:2]
    with torch.no_grad():
        sr = bicubic_resize(to_tensor(lr), (scale * h, scale * w))
    return to_numpy(sr), []


def degrade(sr, lr_size, scale):
    """Forward model used in the DIP loss: the same bicubic downscaling that produced the LR image."""
    if scale == 8:
        return bicubic_resize(sr, lr_size)
    return downscale_x2(bicubic_resize(sr, (2 * lr_size[0], 2 * lr_size[1])))


def dip(lr, scale, device, steps=500, learning_rate=0.01, seed=0):
    # Adapted from the W2 DIP lab (lab-dip-denoise.ipynb): same skip network, fixed noise
    # input z with std 0.1, Adam lr=0.01, 500 iterations. For SR the network output is
    # downscaled before it is compared with the LR image.
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    net = skip(3, 3, num_channels_down=[128] * 5, num_channels_up=[128] * 5,
               num_channels_skip=[4] * 5, upsample_mode='bilinear', pad='reflection').to(device)
    y = to_tensor(lr).to(device)
    h, w = lr.shape[:2]
    z = torch.randn((1, 3, scale * h, scale * w), device=device) * 0.1
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    losses = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = F.mse_loss(degrade(net(z), (h, w), scale), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % 100 == 0:
            print(f'  step {step + 1}/{steps}  loss {loss.item():.6f}', flush=True)
    with torch.no_grad():
        sr = net(z)
    return to_numpy(sr), losses


def siren(lr, scale, device, steps=2000, learning_rate=1e-4, seed=0, chunk=65536):
    # Adapted from the Lab 7 INR notebook (super-resolution cells 6 and 8): same SIREN,
    # Adam lr=1e-4, 2000 steps. Fit (LR coordinate -> RGB), then query the dense HR grid.
    torch.manual_seed(seed)
    net = Siren(in_features=2, out_features=3, hidden_features=256,
                hidden_layers=3, outermost_linear=True).to(device)
    h, w = lr.shape[:2]
    coords = get_mgrid(h, w).unsqueeze(0).to(device)
    target = torch.from_numpy(lr).reshape(1, -1, 3).to(device) * 2 - 1  # lab uses RGB in [-1, 1]
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    losses = []
    for step in range(steps):
        output, _ = net(coords)
        loss = F.mse_loss(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % 500 == 0:
            print(f'  step {step + 1}/{steps}  loss {loss.item():.6f}', flush=True)

    net.eval()
    hr_coords = get_mgrid(scale * h, scale * w)
    with torch.no_grad():  # query in chunks to bound GPU memory
        pixels = torch.cat([net(hr_coords[i:i + chunk].to(device))[0].cpu()
                            for i in range(0, len(hr_coords), chunk)])
    sr = (pixels.reshape(scale * h, scale * w, 3) + 1) / 2
    return sr.numpy(), losses


METHODS = {'bicubic': bicubic, 'dip': dip, 'siren': siren}
