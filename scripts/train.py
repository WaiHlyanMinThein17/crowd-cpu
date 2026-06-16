import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.model import CSRNet
from src.dataset import ShanghaiTechPartB
from configs import paths

EPOCHS = 4
LR = 1e-6
LOSS_SCALE = 1000.0
LOG_EVERY = 50


def main():
    torch.manual_seed(0)
    paths.MODELS_DIR.mkdir(exist_ok=True)
    ds = ShanghaiTechPartB(paths.TRAIN_IMG, paths.TRAIN_GT)
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
    print(f"training samples: {len(ds)}")

    model = CSRNet(pretrained=True)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    mse = nn.MSELoss()

    best_mae = float("inf")
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        running_loss = 0.0
        abs_count_err = 0.0

        for i, (img, target, count) in enumerate(loader, 1):
            opt.zero_grad()
            pred = torch.relu(model(img))
            loss = mse(pred * LOSS_SCALE, target * LOSS_SCALE)
            loss.backward()
            opt.step()

            running_loss += loss.detach().item()
            pred_count = pred.detach().sum().item()
            abs_count_err += abs(pred_count - float(count))

            if i % LOG_EVERY == 0:
                rate = (time.time() - t0) / i
                eta = rate * (len(loader) - i)
                print(f"  epoch {epoch} [{i}/{len(loader)}]  "
                      f"avg_loss={running_loss/i:.4f}  "
                      f"avg_MAE={abs_count_err/i:.2f}  "
                      f"{rate*1000:.0f}ms/img  eta {eta:.0f}s")

        n = len(loader)
        dt = time.time() - t0
        print(f"epoch {epoch}/{EPOCHS}  loss={running_loss/n:.4f}  "
              f"MAE(train)={abs_count_err/n:.2f}  time={dt:.0f}s")

        ckpt = paths.MODELS_DIR / f"csrnet_epoch{epoch}.pth"
        torch.save(model.state_dict(), ckpt)
        epoch_mae = abs_count_err / n
        print(f"  saved {ckpt}")

        if epoch_mae < best_mae:
            best_mae = epoch_mae
            torch.save(model.state_dict(), paths.MODELS_DIR / "csrnet_fp32.pth")
            print(f"  new best (MAE={best_mae:.2f}) -> csrnet_fp32.pth")

    print(f"training done. best train MAE={best_mae:.2f}, saved as csrnet_fp32.pth")


if __name__ == "__main__":
    main()