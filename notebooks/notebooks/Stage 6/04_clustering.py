

"""BRCA-UNSUP — Stage 6

04_clustering.py

Input:
- PCA embeddings produced by 03_dimensionality_reduction.py:
    runs/stage6/dr/pca50.npy   (shape [N, 50])

Output:
- KMeans labels for multiple K:
    runs/stage6/clustering/kmeans_k20.npy
    runs/stage6/clustering/kmeans_k50.npy
    runs/stage6/clustering/kmeans_k100.npy
- HDBSCAN labels:
    runs/stage6/clustering/hdbscan.npy

Notes:
- We cluster on PCA space (not UMAP) to avoid distorted distances.
- HDBSCAN returns -1 for noise.
"""

import os
import numpy as np

from sklearn.cluster import KMeans

# HDBSCAN is a separate package
import hdbscan


# ----------------------------
# CONFIG
# ----------------------------
PCA50_PATH = "/Users/adel/brca-unsup/runs/stage6/dr/pca50.npy"
OUT_DIR = "/Users/adel/brca-unsup/runs/stage6/clustering"

KMEANS_KS = [20, 50, 100]
SEED = 0

# HDBSCAN hyperparams (reasonable starting point)
HDB_MIN_CLUSTER_SIZE = 80
HDB_MIN_SAMPLES = 20


def _save_and_report(path: str, labels: np.ndarray) -> None:
    np.save(path, labels)
    uniq, counts = np.unique(labels, return_counts=True)

    # Compact summary
    if -1 in uniq:
        noise = int(counts[uniq.tolist().index(-1)])
        non_noise = int(labels.size - noise)
        n_clusters = int((uniq != -1).sum())
        print(f"[summary] {os.path.basename(path)}: clusters={n_clusters} | noise={noise} ({noise/labels.size:.1%}) | non-noise={non_noise}")
    else:
        print(f"[summary] {os.path.basename(path)}: clusters={len(uniq)}")


def main() -> None:
    print("=== BRCA-UNSUP Stage 6 | 04_clustering ===")
    print(f"PCA: {PCA50_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)

    print("[load] Loading PCA50...")
    x = np.load(PCA50_PATH)
    if x.ndim != 2 or x.shape[1] != 50:
        raise RuntimeError(f"Expected PCA50 shape [N, 50], got {x.shape}")

    n = x.shape[0]
    print(f"[load] x shape = {x.shape} | dtype={x.dtype}")

    # ----------------------------
    # KMeans
    # ----------------------------
    for k in KMEANS_KS:
        print(f"[kmeans] Fitting KMeans(k={k})...")
        km = KMeans(n_clusters=k, n_init='auto', random_state=SEED)
        labels = km.fit_predict(x).astype(np.int32)
        out_path = os.path.join(OUT_DIR, f"kmeans_k{k}.npy")
        _save_and_report(out_path, labels)
        print(f"[save] {out_path} shape={labels.shape} dtype={labels.dtype}")

    # ----------------------------
    # HDBSCAN
    # ----------------------------
    print(
        f"[hdbscan] Fitting HDBSCAN(min_cluster_size={HDB_MIN_CLUSTER_SIZE}, min_samples={HDB_MIN_SAMPLES})..."
    )
    hdb = hdbscan.HDBSCAN(
        min_cluster_size=HDB_MIN_CLUSTER_SIZE,
        min_samples=HDB_MIN_SAMPLES,
    )
    hlabels = hdb.fit_predict(x).astype(np.int32)
    h_path = os.path.join(OUT_DIR, "hdbscan.npy")
    _save_and_report(h_path, hlabels)
    print(f"[save] {h_path} shape={hlabels.shape} dtype={hlabels.dtype}")

    print("[done] Clustering complete.")


if __name__ == "__main__":
    main()