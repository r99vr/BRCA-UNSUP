# 🧬 BRCA-UNSUP — Unsupervised Tissue Pattern Discovery (TCGA BRCA)

BRCA-UNSUP is a research-style, unsupervised pipeline designed to **discover and characterize fine-grained tissue morphology patterns** from histopathology patches without using clinical labels.  
The project emphasizes **methodological rigor**, **morphology-first analysis**, and **spatial evidence** to separate real signals from structured noise.

> ⚠️ Disclaimer: This project is **not** a diagnostic system and does **not** provide clinical classification.  
> All interpretations are **computational + morphological** and intended for research exploration only.

---

## 1) Motivation

Histopathology slides contain rich morphology. Many meaningful tissue structures may be **under-explored** when analysis is constrained to pre-defined labels.  
This project explores whether self-supervised representations + unsupervised clustering can reveal **coherent tissue families** and their **internal heterogeneity**.

---

## 2) Methodological Philosophy

- ❌ No diagnosis  
- ❌ No clinical labeling  
- ❌ No predefined tissue naming  
- ✅ Morphology-first exploration  
- ✅ Unsupervised discovery and validation  
- ✅ Evidence through **visual inspection** + **robustness checks** + **spatial mapping**

---

## 3) Data (Current Setup)

- Source: **TCGA BRCA** (WSI)
- Patch size: **224×224** (stored in HDF5)
- Dataset format: HDF5 with:
  - `images`: patch pixels
  - `paths`: original patch path (includes coordinates)
  - `slide_id`: source slide identifier

> The pipeline is built to scale, but the current run focuses on a limited number of slides as a controlled research prototype.

---

## 4) Pipeline Overview (Stages)

### Stage 0–4 — Preprocessing & Storage
- Extract patches from WSI
- Filter/clean patches (artifact/background control)
- Apply stain normalization
- Store patches in **HDF5** for stable downstream iteration

### Stage 5 — Representation Learning (Self-supervised)
- Train a self-supervised representation model (VICReg)
- Goal: produce embeddings sensitive to morphology without labels

### Stage 6 — Global Unsupervised Clustering
- Extract embeddings for all patches
- Reduce dimensionality (PCA/UMAP)
- Cluster using:
  - **HDBSCAN**
  - **KMeans** (supporting reference)
- Outcome: several tissue families discovered, with one highly distinctive non-fibrous family identified as the primary signal.

### Stage 7 — Deep, Fine-grained Cluster Dissection (Cluster 6)
Focus: **Cluster 6**, the most distinctive highly cellular family.

Core actions:
1. **Isolation**
   - Extract only cluster-6 samples (indices + embeddings)
2. **Local Representation / Normalization**
   - Compute local z-normalization for higher sensitivity
3. **Sub-clustering**
   - KMeans (k=3..10), main qualitative run: **k=5**
   - (HDBSCAN sub-clustering explored; sensitivity depends on parameters)
4. **Layered Visual Analysis**
   - Near-centroid inspection per sub-cluster
   - Compare nuclear density, organization, texture, and background context
5. **Quantitative sanity checks**
   - Silhouette score (example): PCA50, k=5 ≈ **0.27**
   - Intra-cluster distance vs nearest other centroid distance

Result: Cluster 6 is not a single pattern; it shows **coherent internal sub-structure**.

### Stage 8 — Spatial Mapping (Final Evidence Layer)
Goal: map discovered sub-structures back onto the original slide coordinates to validate whether patterns are **spatially meaningful**.

Actions:
1. Extract `(x,y)` coordinates from patch paths (from HDF5 `paths`)
2. Merge:
   - global patch coords
   - cluster-6 indices
   - sub-cluster assignments (k=5)
3. Visualize:
   - Spatial scatter maps per sub-cluster
   - Density heatmaps per sub-cluster
   - **Overlay visualization** (all sub-clusters together)

Key observation:
- A dominant **core sub-pattern** covers large connected tissue regions
- Smaller sub-patterns appear preferentially at **boundaries / transitional zones**
- A minor component appears more **diffuse / scattered**

This spatial evidence supports that the discovered sub-structure is not arbitrary clustering.

---

## 5) Key Findings (Research-level Summary)

- Self-supervised embeddings + unsupervised clustering can isolate a highly distinctive tissue family (Cluster 6) from a broader patch universe.
- Deep analysis of Cluster 6 reveals **internal heterogeneity** consistent with:
  - a dominant core pattern
  - transitional/boundary variants
  - diffuse variants
- Spatial mapping provides a strong validation layer:
  - sub-patterns show **structured spatial distribution** rather than random scattering.

---

## 6) Outputs

Typical outputs produced by the pipeline include:
- Embeddings:
  - `runs/stage6/embeddings/emb.npy`
- Global clustering labels:
  - `runs/stage6/clustering/*.npy`
- Stage 7 (cluster 6):
  - `stage7_cluster6/data/indices.csv`
  - `stage7_cluster6/data/embeddings/*.npy`
  - `stage7_cluster6/data/labels_kmeans_k5.npy`
  - figures/grids for visual inspection
- Stage 8 (spatial):
  - `stage8_spatial/data/patch_coords.csv`
  - `stage8_spatial/data/cluster6_spatial.csv`
  - overlay maps + density maps in `stage8_spatial/figures`

---

## 7) Limitations

- Unsupervised clusters are **not clinical categories**
- Results depend on:
  - patch extraction strategy
  - stain normalization quality
  - representation quality (VICReg checkpoint)
  - clustering hyperparameters
- Current runs are on a limited set of slides (prototype stage); scaling requires systematic batching and evaluation.

---

## 8) Future Work

- Robustness testing (stability across seeds / resampling / alternative clustering)
- Train a **cluster-specific representation** (VICReg/SimCLR on cluster-6 only) to increase sensitivity to micro-variations
- Boundary quantification:
  - measure which sub-clusters occur at tissue boundaries vs core regions
- If collaborating with experts:
  - perform blinded qualitative review and assess reproducibility across more cases

---

## 9) How to Run (High-level)

> This repository is structured as staged notebooks/scripts.  
> Run each stage in order: preprocessing → embeddings → clustering → deep analysis → spatial mapping.

(Commands and exact paths can be documented in `/docs` as the project is finalized.)

---

## Author

Adel Alasmary  
Computer Science (Final Year) — Research Prototype Projecttouch 