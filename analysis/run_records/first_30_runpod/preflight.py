"""Pod preflight, run from the deployed project directory as root. Writes records/preflight.json only.

Checks CUDA with a tiny matmul, deployed source against the 2001bb9 manifest, hashes the 100 validation
images, and compares all 100 x16 inputs with the Mac list. Exit code 0 only if everything passes.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ops = Path('ops')
records = Path('records')
records.mkdir(exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
rec = {'time_utc': datetime.now(timezone.utc).isoformat(), 'cwd': os.getcwd(), 'uid': os.getuid(),
       'gid': os.getgid(), 'python': sys.executable, 'python_version': platform.python_version(),
       'torch': torch.__version__, 'cuda_build': torch.version.cuda,
       'env': {k: os.environ.get(k) for k in ('TORCH_HOME', 'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH')},
       'nvidia_smi': subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                     '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()}
checks = {}

# CUDA: availability, device, small matmul compared with CPU
checks['cuda_available'] = torch.cuda.is_available()
if checks['cuda_available']:
    rec['cudnn'] = torch.backends.cudnn.version()
    rec['device_count'] = torch.cuda.device_count()
    rec['device_name'] = torch.cuda.get_device_name(0)
    a = torch.randn(16, 16, generator=torch.Generator().manual_seed(0))
    gpu = (a.cuda() @ a.cuda()).cpu()
    torch.cuda.synchronize()
    checks['cuda_a40'] = rec['device_count'] == 1 and 'A40' in rec['device_name']
    checks['cuda_matmul'] = bool(torch.isfinite(gpu).all() and torch.allclose(gpu, a @ a, atol=1e-4))

# Dependencies used by the project
import lpips, skimage, timm, numpy, PIL  # noqa: E401,E402
rec['packages'] = {'numpy': numpy.__version__, 'pillow': PIL.__version__, 'scikit-image': skimage.__version__,
                   'timm': timm.__version__, 'lpips': getattr(lpips, '__version__', 'unknown')}

# Deployed source equals the 2001bb9 manifest made on the Mac
manifest = json.loads((ops / 'source_sha256.json').read_text())
changed = [f for f, h in manifest.items() if not Path(f).is_file() or sha(f) != h]
checks['source_matches_2001bb9'] = not changed
rec['source_mismatch'] = changed

# Data: all 100 validation HR + LR x8 files present; hashes saved for the after-run comparison
ids = Path('test_ids.txt').read_text().split()
data, missing = {}, []
for i in ids:
    for p in (f'data/DIV2K/DIV2K_valid_HR/{i}.png', f'data/DIV2K/DIV2K_valid_LR_x8/{i}x8.png'):
        (data.__setitem__(p, sha(p)) if Path(p).is_file() else missing.append(p))
(records / 'data_sha256_before.json').write_text(json.dumps(data, indent=1))
checks['data_complete'] = not missing
rec['data_missing'] = missing

# x16 inputs: all 100 must match the Mac list exactly
sys.path.insert(0, os.getcwd())  # the script lives in ops/, the project modules one level up
from data import load_lr  # noqa: E402
mac = dict(line.split() for line in (ops / 'x16_input_sha256_mac.txt').read_text().splitlines())
pod = {i: hashlib.sha256(load_lr('data/DIV2K', 'valid', i, 16).tobytes()).hexdigest() for i in ids}
(records / 'x16_input_sha256_pod.txt').write_text(''.join(f'{i} {pod[i]}\n' for i in ids))
mismatch = [i for i in ids if mac.get(i) != pod[i]]
checks['x16_hashes_100_match'] = len(mac) == 100 and not mismatch
rec['x16_matched'] = 100 - len(mismatch)
rec['x16_mismatch'] = mismatch

rec['checks'] = checks
rec['passed'] = all(checks.values())
(records / 'preflight.json').write_text(json.dumps(rec, indent=1))
print(json.dumps({k: rec[k] for k in ('passed', 'checks', 'x16_matched', 'x16_mismatch', 'source_mismatch',
                                       'data_missing', 'torch', 'nvidia_smi', 'uid', 'python')}, indent=1))
sys.exit(0 if rec['passed'] else 1)
