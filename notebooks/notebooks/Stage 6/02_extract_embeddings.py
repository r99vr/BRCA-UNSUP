

"""BRCA-UNSUP — Stage 6

02_extract_embeddings.py

Goal:
- Load the trained VICReg checkpoint (encoder weights)
- Iterate over patches stored in an HDF5 dataset
- Extract one embedding per patch using the encoder (ResNet18 backbone)
- Save embeddings + indices to disk for downstream PCA/UMAP/clustering

Notes:
- This script is CPU-friendly (MacBook).
- It saves embeddings as a standard .npy via `np.save` (reliable loading later).
- It also saves patch indices (0..N-1) so we can join with metadata later.
"""

import os
from typing import Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ----------------------------
# CONFIG (edit if needed)
# ----------------------------
CKPT_PATH = "/Users/adel/brca-unsup/runs/vicreg_stage5/vicreg_epoch004.pt"
H5_PATH = "/Users/adel/brca-unsup/data/processed/stage4_hdf5/c_keep_norm224.h5"
H5_KEY = "images"

OUT_DIR = "/Users/adel/brca-unsup/runs/stage6/embeddings"
EMB_OUT = os.path.join(OUT_DIR, "emb.npy")
IDX_OUT = os.path.join(OUT_DIR, "idx.npy")

BATCH_SIZE = 64
NUM_WORKERS = 0  # Mac stability; you can try 2 later
PIN_MEMORY = False

# If your HDF5 images are already float in [0,1], keep this True.
# If they are uint8 [0..255], we'll scale to [0,1] automatically.
ASSUME_FLOAT01 = False


# ----------------------------
# DATASET
# ----------------------------
class H5Patches(Dataset):
    """Lazily reads patches from an HDF5 dataset.

    Expected shape: [N, H, W, 3] (HWC), RGB.
    Output: (tensor CHW float32 in [0,1], index)
    """

    def __init__(self, h5_path: str, key: str, assume_float01: bool = False):
        self.h5_path = h5_path
        self.key = key
        self.assume_float01 = assume_float01
        self._h5 = None
        self._ds = None

        with h5py.File(self.h5_path, "r") as f:
            if self.key not in f:
                raise KeyError(f"Dataset key '{self.key}' not found in {self.h5_path}. Keys: {list(f.keys())}")
            self.n = int(f[self.key].shape[0])

    def _ensure_open(self) -> None:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
            self._ds = self._h5[self.key]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        self._ensure_open()
        x = self._ds[idx]  # usually uint8 HWC or float HWC

        x = x.astype(np.float32)
        if not self.assume_float01:
            # if values look like 0..255, scale down
            if x.max() > 1.5:
                x = x / 255.0
        # HWC -> CHW
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x), idx


# ----------------------------
# MODEL: ResNet18 encoder
# ----------------------------
def build_resnet18_encoder() -> nn.Module:
    """ResNet18 backbone with fc removed (outputs a 512-d vector)."""
    from torchvision.models import resnet18

    m = resnet18(weights=None)
    m.fc = nn.Identity()
    return m


def load_encoder_from_vicreg_ckpt(encoder: nn.Module, ckpt_path: str) -> nn.Module:
    """Loads ONLY encoder.* weights from a VICReg checkpoint.

    Your checkpoint structure (confirmed):
      ckpt is a dict with ckpt['model'] holding parameter tensors.

    We keep keys starting with 'encoder.' and strip that prefix.
    """

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError("Unexpected checkpoint format. Expected a dict with key 'model'.")

    sd = ckpt["model"]
    cleaned = {}
    for k, v in sd.items():
        if not k.startswith("encoder."):
            continue
        cleaned[k.replace("encoder.", "", 1)] = v

    missing, unexpected = encoder.load_state_dict(cleaned, strict=False)

    # For ResNet18(fc=Identity), missing/unexpected should be empty (or very small).
    print("[ckpt] Loaded encoder weights")
    print(f"[ckpt] Missing keys: {len(missing)}")
    if missing:
        print("  ", missing[:20], "..." if len(missing) > 20 else "")
    print(f"[ckpt] Unexpected keys: {len(unexpected)}")
    if unexpected:
        print("  ", unexpected[:20], "..." if len(unexpected) > 20 else "")

    return encoder


# ----------------------------
# EMBEDDING EXTRACTION
# ----------------------------
@torch.no_grad()
def extract_embeddings() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    ds = H5Patches(H5_PATH, H5_KEY, assume_float01=ASSUME_FLOAT01)
    dl = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    encoder = build_resnet18_encoder()
    encoder = load_encoder_from_vicreg_ckpt(encoder, CKPT_PATH)
    encoder.eval()

    # Peek first batch to get embedding dim D
    xb0, _ = next(iter(dl))
    z0 = encoder(xb0)
    if z0.ndim != 2:
        raise RuntimeError(f"Expected embeddings to be [B, D], got shape {tuple(z0.shape)}")

    N = len(ds)
    D = int(z0.shape[1])
    print(f"[data] N={N} patches | embedding dim D={D}")

    # Pre-allocate arrays in RAM (float32). If N is huge and RAM is tight,
    # we can switch to chunked HDF5 saving later.
    emb = np.zeros((N, D), dtype=np.float32)
    idxs = np.zeros((N,), dtype=np.int64)

    pbar = tqdm(total=N, desc="Extract embeddings", unit="patch")
    for xb, ib in dl:
        zb = encoder(xb).cpu().numpy().astype(np.float32)
        ib_np = np.asarray(ib, dtype=np.int64)

        emb[ib_np] = zb
        idxs[ib_np] = ib_np

        pbar.update(len(ib_np))
    pbar.close()

    np.save(EMB_OUT, emb)
    np.save(IDX_OUT, idxs)

    print(f"[save] {EMB_OUT}  shape={emb.shape} dtype={emb.dtype}")
    print(f"[save] {IDX_OUT}  shape={idxs.shape} dtype={idxs.dtype}")


def main() -> None:
    print("=== BRCA-UNSUP Stage 6 | 02_extract_embeddings ===")
    print(f"CKPT: {CKPT_PATH}")
    print(f"H5:   {H5_PATH}   key='{H5_KEY}'")
    print(f"OUT:  {OUT_DIR}")
    extract_embeddings()


if __name__ == "__main__":
    main()