import os
from pathlib import Path


# =========================
# CARTELLA PRINCIPALE
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent


# =========================
# DATASET
# =========================

# Se esiste la variabile d'ambiente SIDD_DATASET_PATH,
# viene utilizzato quel percorso.
#
# Altrimenti viene usato il percorso locale predefinito:
# SIDD-progetto/dataset/SIDD_Small_sRGB_Only/Data

DATASET_ROOT = Path(
    os.getenv(
        "SIDD_DATASET_PATH",
        PROJECT_ROOT
        / "dataset"
        / "SIDD_Small_sRGB_Only"
        / "Data"
    )
)


# =========================
# OUTPUT
# =========================

OUTPUT_DIR = PROJECT_ROOT / "outputs"