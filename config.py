"""
Shared configuration for the Cell Type Annotation project.

Centralises paths, constants, and color palettes used across all scripts.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    PROJECT_DIR
    / ".."
    / ".."
    / ".cache"
    / "kagglehub"
    / "competitions"
    / "26-spring-cell-type-annotation"
).resolve()
OUTPUT_DIR = PROJECT_DIR / "outputs"

TRAIN_PATH = DATA_DIR / "train.h5ad"
TEST_PATH = DATA_DIR / "test.h5ad"

# ── Preprocessing hyper-parameters ─────────────────────────────────────────────
N_LSI_COMPONENTS = 50  # Total SVD components (1st is dropped → 49 usable)
RANDOM_STATE = 42

# ── Cell type colour palette ──────────────────────────────────────────────────
# Curated for the hematopoietic differentiation hierarchy.
# Ordered from stem (warm) → progenitor (cool) → mature (blue).
CELL_TYPE_COLORS = {
    "HSC":  "#E63946",  # Red – stem cells
    "MPP":  "#F4A261",  # Orange – multipotent
    "LMPP": "#E9C46A",  # Gold – lymphoid-primed
    "CMP":  "#2A9D8F",  # Teal – common myeloid
    "CLP":  "#264653",  # Dark blue – common lymphoid
    "GMP":  "#7209B7",  # Purple – granulocyte-monocyte
    "MEP":  "#F72585",  # Pink – megakaryocyte-erythrocyte
    "mono": "#4CC9F0",  # Light blue – monocyte
    "pDC":  "#4361EE",  # Blue – plasmacytoid dendritic
    "UNK":  "#ADB5BD",  # Grey – unknown
}

# ── Batch colour palette ──────────────────────────────────────────────────────
BATCH_COLORS = {
    "BM0828":  "#FF6B6B",
    "BM1077":  "#4ECDC4",
    "BM1137":  "#45B7D1",
    "BM1214":  "#96CEB4",
    "BM0106":  "#FFEAA7",
    "PB1022":  "#DDA0DD",
    "BM4983*": "#98D8C8",
}
