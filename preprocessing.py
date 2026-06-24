"""
scATAC-seq preprocessing pipeline: Binarize → TF-IDF → LSI.

This module implements the standard scATAC-seq analysis pipeline used by
Signac (Stuart et al., 2021) and ArchR.  The key insight is that scATAC-seq
data is essentially binary (chromatin open / closed), so we:

  1. Binarize the fragment-count matrix
  2. Apply TF-IDF to up-weight rare, cell-type-specific peaks
  3. Run Truncated SVD (LSI) for dimensionality reduction, dropping the
     first component which correlates with sequencing depth rather than
     biology.

Usage
-----
    from preprocessing import preprocess_atacseq
    X_lsi, svd_model = preprocess_atacseq(adata, n_components=50)
"""
from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

logger = logging.getLogger(__name__)


# ── Step 1: Binarize ──────────────────────────────────────────────────────────

def binarize(X: sp.spmatrix) -> sp.csr_matrix:
    """Convert a count matrix to binary (any value > 0 → 1).

    For scATAC-seq the biological signal is *whether* a region is accessible,
    not how many fragments landed there (which is largely a depth artefact).
    """
    X_bin = X.copy().tocsr()
    X_bin.data = np.ones_like(X_bin.data)
    return X_bin


# ── Step 2: TF-IDF ────────────────────────────────────────────────────────────

def tfidf_normalize(X: sp.csr_matrix) -> sp.csr_matrix:
    """Signac-style TF-IDF normalisation for scATAC-seq.

    TF(i, j) = x_ij / Σ_j x_ij        (row-normalise each cell)
    IDF(j)   = log(1 + N / (1 + n_j))  (n_j = #cells with peak j open)

    The product TF × IDF up-weights peaks that are open in few cells
    (= cell-type-specific regulatory elements) and down-weights
    housekeeping peaks.
    """
    n_cells = X.shape[0]

    # Term frequency – row-wise normalisation
    tf = X.astype(np.float64).copy()
    row_sums = np.asarray(tf.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1  # guard against empty cells
    tf = sp.diags(1.0 / row_sums) @ tf

    # Inverse document frequency
    col_nnz = np.asarray((X > 0).sum(axis=0)).ravel()
    idf = np.log1p(n_cells / (1.0 + col_nnz))

    # TF-IDF
    return (tf @ sp.diags(idf)).tocsr()


# ── Step 3: LSI ───────────────────────────────────────────────────────────────

def run_lsi(
    X_tfidf: sp.csr_matrix,
    n_components: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, TruncatedSVD]:
    """Latent Semantic Indexing via TruncatedSVD.

    Returns
    -------
    X_lsi : ndarray, shape (n_cells, n_components - 1)
        LSI embeddings with the 1st component dropped.
    svd   : TruncatedSVD
        Fitted model (useful for transforming test data later).
    """
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_lsi = svd.fit_transform(X_tfidf)

    evr = svd.explained_variance_ratio_
    logger.info(
        "LSI explained variance (top-5): %s",
        np.array2string(evr[:5], precision=4),
    )
    logger.info(
        "Total explained variance (%d components): %.4f",
        n_components, evr.sum(),
    )
    logger.info(
        "Dropping component 0 (%.4f var) – correlates with depth, not biology",
        evr[0],
    )

    return X_lsi[:, 1:], svd


# ── Full pipeline ─────────────────────────────────────────────────────────────

def preprocess_atacseq(
    adata: ad.AnnData,
    n_components: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, TruncatedSVD]:
    """Run the full Binarize → TF-IDF → LSI pipeline.

    Parameters
    ----------
    adata : AnnData
        Raw scATAC-seq counts (cells × peaks).
    n_components : int
        Number of SVD components to compute (1st is dropped).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X_lsi : ndarray, shape (n_cells, n_components - 1)
    svd   : fitted TruncatedSVD model
    """
    logger.info("Input: %d cells × %d peaks", adata.n_obs, adata.n_vars)

    logger.info("Step 1/3 – Binarizing count matrix …")
    X_bin = binarize(adata.X)
    density = X_bin.nnz / (X_bin.shape[0] * X_bin.shape[1])
    logger.info("  density after binarisation: %.4f", density)

    logger.info("Step 2/3 – TF-IDF normalisation …")
    X_tfidf = tfidf_normalize(X_bin)

    logger.info("Step 3/3 – LSI with %d components …", n_components)
    X_lsi, svd = run_lsi(X_tfidf, n_components, random_state)
    logger.info("  output embedding shape: %s", X_lsi.shape)

    return X_lsi, svd
