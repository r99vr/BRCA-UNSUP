

"""BRCA-UNSUP — Stage 5 (VICReg) Training

This script trains an encoder on stain-normalized H&E patches stored in an HDF5 file.
Input (Stage 4 output): ../../../data/processed/stage4_hdf5/c_keep_norm224.h5
Dataset key for images: images

Outputs:
- runs/vicreg_stage5/vicreg_epochXXX.pt (checkpoints)
- runs/vicreg_stage5/encoder_final.pt (encoder weights only)

Run:
  python notebooks/notebooks/stage5/05b_vicreg_train.py
"""

import os
import time
import h5py
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import torchvision.models as models


# -------------------------
# Config (SAFE START)
# -------------------------
# Resolve paths relative to THIS file, so you can run the script from anywhere.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# This file lives in: <project_root>/notebooks/notebooks/stage5/
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "../../.."))

H5_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "stage4_hdf5",
    "c_keep_norm224.h5",
)
DATASET_KEY = "images"

OUT_DIR = os.path.join(PROJECT_ROOT, "runs", "vicreg_stage5")
BACKBONE = "resnet18"      # safe start; switch to "resnet50" if you want later
PROJ_DIM = 4096            # safe start; switch to 8192 if you want later

# CPU/HDF5 speed-up settings (macOS often runs faster with num_workers=0 for h5py)
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
PRINT_EVERY = 50
SEED = 1337

# VICReg coefficients (common defaults)
SIM_COEFF = 25.0
STD_COEFF = 25.0
COV_COEFF = 1.0


def seed_everything(seed: int = 1337) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Determinism is slower; keep false for speed.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def build_transforms():
    """Light augmentations suitable for histology (no strong color jitter)."""
    return T.Compose(
        [
            T.RandomResizedCrop(
                224,
                scale=(0.85, 1.0),
                ratio=(0.95, 1.05),
                interpolation=InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=10),
            T.ToTensor(),
        ]
    )


class H5PatchesTwoViews(Dataset):
    """Returns two augmented views (x1, x2) of the same patch."""

    def __init__(self, h5_path: str, dataset_key: str, transform):
        self.h5_path = h5_path
        self.dataset_key = dataset_key
        self.transform = transform

        with h5py.File(self.h5_path, "r") as f:
            self.length = int(f[self.dataset_key].shape[0])

    def __len__(self):
        return self.length

    def __getitem__(self, idx: int):
        with h5py.File(self.h5_path, "r") as f:
            arr = f[self.dataset_key][idx]  # (224,224,3) uint8

        if isinstance(arr, np.ndarray) and arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)

        img = Image.fromarray(arr).convert("RGB")
        x1 = self.transform(img)
        x2 = self.transform(img)
        return x1, x2


class VICRegModel(nn.Module):
    def __init__(self, backbone: str = "resnet18", proj_dim: int = 4096):
        super().__init__()

        if backbone == "resnet50":
            net = models.resnet50(weights=None)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
        elif backbone == "resnet18":
            net = models.resnet18(weights=None)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.encoder = net
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        z = self.projector(h)
        return z


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    eps: float = 1e-4,
):
    # Invariance
    repr_loss = F.mse_loss(z1, z2)

    # Variance
    z1 = z1 - z1.mean(dim=0)
    z2 = z2 - z2.mean(dim=0)

    std_z1 = torch.sqrt(z1.var(dim=0) + eps)
    std_z2 = torch.sqrt(z2.var(dim=0) + eps)
    std_loss = torch.mean(F.relu(1 - std_z1)) + torch.mean(F.relu(1 - std_z2))

    # Covariance
    n, d = z1.shape
    cov_z1 = (z1.T @ z1) / (n - 1)
    cov_z2 = (z2.T @ z2) / (n - 1)
    cov_loss = off_diagonal(cov_z1).pow_(2).sum().div(d) + off_diagonal(cov_z2).pow_(2).sum().div(d)

    loss = sim_coeff * repr_loss + std_coeff * std_loss + cov_coeff * cov_loss

    parts = {
        "repr": float(repr_loss.detach().cpu().item()),
        "std": float(std_loss.detach().cpu().item()),
        "cov": float(cov_loss.detach().cpu().item()),
    }
    return loss, parts


def main():
    seed_everything(SEED)

    os.makedirs(OUT_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device={device}")
    print(f"[INFO] h5_path={H5_PATH}")
    print(f"[INFO] dataset_key={DATASET_KEY}")
    print(f"[INFO] backbone={BACKBONE} proj_dim={PROJ_DIM} batch_size={BATCH_SIZE} epochs={EPOCHS}")

    tf = build_transforms()
    ds = H5PatchesTwoViews(H5_PATH, DATASET_KEY, tf)

    dl = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    model = VICRegModel(backbone=BACKBONE, proj_dim=PROJ_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    use_amp = device == "cuda"
    if use_amp:
        scaler = torch.amp.GradScaler("cuda")
    else:
        scaler = None

    global_step = 0
    model.train()

    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        ep_loss = 0.0
        for (x1, x2) in dl:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                z1 = model(x1)
                z2 = model(x2)
                loss, parts = vicreg_loss(
                    z1,
                    z2,
                    sim_coeff=SIM_COEFF,
                    std_coeff=STD_COEFF,
                    cov_coeff=COV_COEFF,
                )

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            ep_loss += float(loss.detach().cpu().item())
            global_step += 1

            if global_step % PRINT_EVERY == 0:
                print(
                    f"ep {ep} step {global_step} | loss {loss.item():.3f} | "
                    f"repr {parts['repr']:.3f} std {parts['std']:.3f} cov {parts['cov']:.3f}"
                )

        avg = ep_loss / max(1, len(dl))
        elapsed = time.time() - t0
        print(f"[EPOCH] {ep}/{EPOCHS} avg_loss={avg:.4f} elapsed={elapsed/60:.1f} min")

        ckpt_path = os.path.join(OUT_DIR, f"vicreg_epoch{ep:03d}.pt")
        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "backbone": BACKBONE,
                "proj_dim": PROJ_DIM,
                "h5_path": H5_PATH,
                "dataset_key": DATASET_KEY,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "sim_coeff": SIM_COEFF,
                "std_coeff": STD_COEFF,
                "cov_coeff": COV_COEFF,
                "seed": SEED,
            },
            ckpt_path,
        )
        print(f"[SAVE] {ckpt_path}")

    # Save encoder only (for Stage 6 embedding extraction)
    enc_path = os.path.join(OUT_DIR, "encoder_final.pt")
    torch.save(model.encoder.state_dict(), enc_path)
    print(f"[SAVE] {enc_path}")


if __name__ == "__main__":
    main()