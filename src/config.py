"""Central configuration for Project 1 (paths and constants)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
PBI = ROOT / "powerbi"
PBI_DATA = PBI / "data"
for _p in (DATA, MODELS, OUT, PBI_DATA, OUT / "eda"):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
N_STORES = 50
N_PRODUCTS = 55
HORIZON = 16

# Chronological split (all dates inclusive)
TRAIN_END = "2025-09-30"
VAL_START, VAL_END = "2025-10-01", "2025-11-15"
TEST_START, TEST_END = "2025-11-16", "2025-12-31"

RAW_CSV = DATA / "raw_sales.csv"
CLEAN_PARQUET = DATA / "sales_clean.parquet"
STORES_CSV = DATA / "dim_store.csv"
PRODUCTS_CSV = DATA / "dim_product.csv"
FUTURE_PLAN_CSV = DATA / "future_promo_plan.csv"
