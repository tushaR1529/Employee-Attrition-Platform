from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
PROCESSED = ROOT / "data/processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
MODEL_PATH = MODELS / "attrition_pipeline.joblib"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
SELECTION_METRIC = "pr_auc"      # best model chosen on mean CV PR-AUC (imbalanced target)
THRESHOLD_BETA = 2               # F-beta used to tune decision threshold (2 = favour recall)
RISK_BINS = (0.30, 0.60)         # Low < 0.30 <= Medium < 0.60 <= High

for p in (PROCESSED, MODELS, FIGS):
    p.mkdir(parents=True, exist_ok=True)
