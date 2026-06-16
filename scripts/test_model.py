import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.model import SimpleCSRNet

model = SimpleCSRNet()
model.eval()

n_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {n_params:,}")

# Test variable input sizes (the resolution sweep needs this to work).
for (h, w) in [(768, 1024), (576, 768), (384, 512)]:
    x = torch.randn(1, 3, h, w)
    with torch.no_grad():
        y = model(x)
    print(f"input {1,3,h,w} -> output {tuple(y.shape)}  "
          f"(expected ~1/8: {h//8}x{w//8})  sum={float(y.sum()):.3f}")