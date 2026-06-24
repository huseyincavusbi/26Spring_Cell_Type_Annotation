#!/usr/bin/env python3
"""
01_visualize.py — UMAP visualisation of scATAC-seq data.

Pipeline
--------
  Load h5ad → Binarize → TF-IDF → LSI (50 → 49 dims) → UMAP (2D) → Plot

Outputs  (→ outputs/)
-------
  umap_cell_type.png  – UMAP coloured by the 10 hematopoietic cell types
  umap_batch.png      – UMAP coloured by the 7 sample batches
"""
from __future__ import annotations

import logging
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import umap

from config import (
    BATCH_COLORS,
    CELL_TYPE_COLORS,
    N_LSI_COMPONENTS,
    OUTPUT_DIR,
    RANDOM_STATE,
    TRAIN_PATH,
)
from preprocessing import preprocess_atacseq

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-5s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── UMAP ───────────────────────────────────────────────────────────────────────

def compute_umap(
    X: np.ndarray,
    n_neighbors: int = 30,
    min_dist: float = 0.3,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Compute a 2-D UMAP embedding from LSI components.

    Uses cosine distance which is standard for TF-IDF-based embeddings.
    """
    logger.info(
        "Computing UMAP  (n_neighbors=%d, min_dist=%.2f, metric=cosine) …",
        n_neighbors, min_dist,
    )
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        metric="cosine",
    )
    embedding = reducer.fit_transform(X)
    logger.info("UMAP embedding shape: %s", embedding.shape)
    return embedding


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_umap(
    embedding: np.ndarray,
    labels,
    color_map: dict[str, str],
    title: str,
    output_path: Path,
    *,
    point_size: int = 18,
    figsize: tuple[int, int] = (10, 8),
) -> None:
    """Save a publication-quality UMAP scatter plot."""
    fig, ax = plt.subplots(figsize=figsize, dpi=150)

    # Plot each category, with UNK rendered last (on top, for visibility)
    unique_labels = sorted(labels.unique(), key=lambda x: (x == "UNK", x))

    for label in unique_labels:
        mask = labels == label
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=color_map.get(label, "#999999"),
            label=f"{label} ({mask.sum()})",
            s=point_size,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.3,
        )

    ax.set_xlabel("UMAP 1", fontsize=12)
    ax.set_ylabel("UMAP 2", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=True,
        framealpha=0.9,
        fontsize=9,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    logger.info("Saved → %s", output_path)
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 60)
    logger.info(" scATAC-seq UMAP Visualisation Pipeline")
    logger.info("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load
    logger.info("Loading training data from %s …", TRAIN_PATH)
    adata = ad.read_h5ad(TRAIN_PATH)
    logger.info("Loaded: %d cells × %d peaks", adata.n_obs, adata.n_vars)

    # 2. Preprocess
    X_lsi, _svd = preprocess_atacseq(adata, n_components=N_LSI_COMPONENTS)

    # 3. UMAP
    embedding = compute_umap(X_lsi)

    # 4. Plots
    logger.info("Generating cell-type UMAP …")
    plot_umap(
        embedding=embedding,
        labels=adata.obs["cell_type"],
        color_map=CELL_TYPE_COLORS,
        title="scATAC-seq UMAP — Cell Types  (Binarize → TF-IDF → LSI)",
        output_path=OUTPUT_DIR / "umap_cell_type.png",
    )

    logger.info("Generating batch UMAP …")
    plot_umap(
        embedding=embedding,
        labels=adata.obs["batch"],
        color_map=BATCH_COLORS,
        title="scATAC-seq UMAP — Batches  (Binarize → TF-IDF → LSI)",
        output_path=OUTPUT_DIR / "umap_batch.png",
    )

    logger.info("=" * 60)
    logger.info(" Done!  Check outputs/ for figures.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
