

"""BRCA-UNSUP — Stage 6

03_dimensionality_reduction.py

Input:
- Embeddings saved by 02_extract_embeddings.py

Output:
- PCA50:   runs/stage6/dr/pca50.npy
- UMAP2D:  runs/stage6/dr/umap2.npy

Why PCA -> UMAP?
- PCA (to ~50 dims) stabilizes and denoises before UMAP.
- UMAP is used for visualization; we will cluster on PCA space (not UMAP).
"""

import os
import numpy as np
from sklearn.decomposition import PCA

# UMAP package name is `umap-learn`, imported as `umap`
import umap


# ----------------------------
# CONFIG
# ----------------------------
EMB_PATH = "/Users/adel/brca-unsup/runs/stage6/embeddings/emb.npy"
OUT_DIR = "/Users/adel/brca-unsup/runs/stage6/dr"

PCA_DIM = 50
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.10
SEED = 0


def main() -> None:
    print("=== BRCA-UNSUP Stage 6 | 03_dimensionality_reduction ===")
    print(f"EMB: {EMB_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)

    print("[load] Loading embeddings...")
    emb = np.load(EMB_PATH)  # shape: [N, D]
    if emb.ndim != 2:
        raise RuntimeError(f"Expected emb to be 2D [N, D], got shape {emb.shape}")

    n, d = emb.shape
    print(f"[load] emb shape = ({n}, {d}) | dtype={emb.dtype}")

    # ----------------------------
    # PCA -> 50D
    # ----------------------------
    print(f"[pca] Fitting PCA to {PCA_DIM} dims...")
    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    pca50 = pca.fit_transform(emb).astype(np.float32)

    var = float(np.sum(pca.explained_variance_ratio_))
    print(f"[pca] Explained variance (sum) = {var:.4f}")

    pca_path = os.path.join(OUT_DIR, "pca50.npy")
    np.save(pca_path, pca50)
    print(f"[save] {pca_path} shape={pca50.shape} dtype={pca50.dtype}")

    # ----------------------------
    # UMAP -> 2D (for visualization)
    # ----------------------------
    print("[umap] Running UMAP to 2D...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=SEED,
    )
    umap2 = reducer.fit_transform(pca50).astype(np.float32)

    umap_path = os.path.join(OUT_DIR, "umap2.npy")
    np.save(umap_path, umap2)
    print(f"[save] {umap_path} shape={umap2.shape} dtype={umap2.dtype}")

    print("[done] Dimensionality reduction complete.")


if __name__ == "__main__":
    main()