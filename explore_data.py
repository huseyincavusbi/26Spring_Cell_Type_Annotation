"""
Explore the 26Spring Cell Type Annotation dataset.
Inspects train.h5ad and test.h5ad to understand structure, metadata, and contents.
"""
import anndata as ad
import numpy as np
import pandas as pd

DATA_DIR = "../../.cache/kagglehub/competitions/26-spring-cell-type-annotation"

def separator(title):
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")

# ── TRAIN ──────────────────────────────────────────────────────────────────────
separator("TRAIN DATA")
train = ad.read_h5ad(f"{DATA_DIR}/train.h5ad")

print(f"\n▸ AnnData object shape: {train.shape}")
print(f"  → {train.n_obs} cells × {train.n_vars} genes")

print(f"\n▸ X matrix type: {type(train.X)}")
print(f"  dtype: {train.X.dtype}")
if hasattr(train.X, 'format'):
    print(f"  sparse format: {train.X.format}")
    print(f"  nnz (non-zero entries): {train.X.nnz}")
    print(f"  density: {train.X.nnz / (train.n_obs * train.n_vars):.4f}")
    # Sample some values
    dense_sample = train.X[:5, :10].toarray()
else:
    dense_sample = train.X[:5, :10]
print(f"\n  Sample X[0:5, 0:10]:\n{dense_sample}")

# Min/max values
if hasattr(train.X, 'data'):
    print(f"\n  X value range: [{train.X.data.min():.4f}, {train.X.data.max():.4f}]")
    print(f"  X mean (non-zero): {train.X.data.mean():.4f}")

# obs (cell metadata)
print(f"\n▸ obs (cell metadata) columns: {list(train.obs.columns)}")
print(f"  obs index name: {train.obs.index.name}")
print(f"  obs dtypes:")
for col in train.obs.columns:
    print(f"    {col}: {train.obs[col].dtype} — {train.obs[col].nunique()} unique values")

# Show value counts for key columns
for col in train.obs.columns:
    n_unique = train.obs[col].nunique()
    if n_unique <= 50:
        print(f"\n  Value counts for '{col}' ({n_unique} unique):")
        vc = train.obs[col].value_counts()
        for val, count in vc.items():
            print(f"    {val}: {count} ({count/train.n_obs*100:.1f}%)")

print(f"\n  First 5 obs rows:")
print(train.obs.head())

# var (gene metadata)
print(f"\n▸ var (gene metadata) columns: {list(train.var.columns)}")
print(f"  var index name: {train.var.index.name}")
if len(train.var.columns) > 0:
    print(f"  var dtypes:")
    for col in train.var.columns:
        print(f"    {col}: {train.var[col].dtype}")
print(f"\n  First 10 gene names: {list(train.var_names[:10])}")
print(f"  Last 10 gene names: {list(train.var_names[-10:])}")

# Additional layers
print(f"\n▸ Layers: {list(train.layers.keys()) if train.layers else 'None'}")
print(f"▸ obsm (embeddings): {list(train.obsm.keys()) if train.obsm else 'None'}")
print(f"▸ obsp: {list(train.obsp.keys()) if train.obsp else 'None'}")
print(f"▸ varm: {list(train.varm.keys()) if train.varm else 'None'}")
print(f"▸ varp: {list(train.varp.keys()) if train.varp else 'None'}")
print(f"▸ uns (unstructured): {list(train.uns.keys()) if train.uns else 'None'}")

# If there are embeddings, show shape
for key in train.obsm.keys():
    print(f"  obsm['{key}'] shape: {train.obsm[key].shape}")

# ── TEST ───────────────────────────────────────────────────────────────────────
separator("TEST DATA")
test = ad.read_h5ad(f"{DATA_DIR}/test.h5ad")

print(f"\n▸ AnnData object shape: {test.shape}")
print(f"  → {test.n_obs} cells × {test.n_vars} genes")

print(f"\n▸ X matrix type: {type(test.X)}")
print(f"  dtype: {test.X.dtype}")
if hasattr(test.X, 'format'):
    print(f"  sparse format: {test.X.format}")
    print(f"  nnz (non-zero entries): {test.X.nnz}")
    print(f"  density: {test.X.nnz / (test.n_obs * test.n_vars):.4f}")

print(f"\n▸ obs (cell metadata) columns: {list(test.obs.columns)}")
for col in test.obs.columns:
    n_unique = test.obs[col].nunique()
    print(f"    {col}: {test.obs[col].dtype} — {n_unique} unique values")
    if n_unique <= 50:
        print(f"    Value counts for '{col}':")
        vc = test.obs[col].value_counts()
        for val, count in vc.items():
            print(f"      {val}: {count} ({count/test.n_obs*100:.1f}%)")

print(f"\n  First 5 obs rows:")
print(test.obs.head())

print(f"\n▸ var (gene metadata) columns: {list(test.var.columns)}")
print(f"\n▸ Layers: {list(test.layers.keys()) if test.layers else 'None'}")
print(f"▸ obsm (embeddings): {list(test.obsm.keys()) if test.obsm else 'None'}")
print(f"▸ uns (unstructured): {list(test.uns.keys()) if test.uns else 'None'}")

# ── OVERLAP ────────────────────────────────────────────────────────────────────
separator("GENE OVERLAP")
train_genes = set(train.var_names)
test_genes = set(test.var_names)
print(f"\n▸ Train genes: {len(train_genes)}")
print(f"▸ Test genes: {len(test_genes)}")
print(f"▸ Intersection: {len(train_genes & test_genes)}")
print(f"▸ In train only: {len(train_genes - test_genes)}")
print(f"▸ In test only: {len(test_genes - train_genes)}")
print(f"▸ Genes match perfectly: {list(train.var_names) == list(test.var_names)}")

separator("SUMMARY")
print(f"""
Dataset: 26Spring - Cell Type Annotation
Task: Classify cells into cell types based on gene expression

Train: {train.n_obs} cells × {train.n_vars} genes
Test:  {test.n_obs} cells × {test.n_vars} genes
Target column in train.obs: {[c for c in train.obs.columns if 'type' in c.lower() or 'label' in c.lower() or 'cell' in c.lower() or 'class' in c.lower() or 'ann' in c.lower()]}
All obs columns: {list(train.obs.columns)}
""")

print("\nDone! ✅")
