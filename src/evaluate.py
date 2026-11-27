"""Plots + explainability for the saved best model. Run: python -m src.evaluate"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from . import config
from .preprocess import get_split


def main():
    art = joblib.load(config.MODEL_PATH)
    pipe, thr = art["pipeline"], art["threshold"]
    _, X_te, _, y_te = get_split()

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    RocCurveDisplay.from_estimator(pipe, X_te, y_te, ax=ax[0]); ax[0].set_title("ROC")
    PrecisionRecallDisplay.from_estimator(pipe, X_te, y_te, ax=ax[1]); ax[1].set_title("Precision-Recall")
    pred = (pipe.predict_proba(X_te)[:, 1] >= thr).astype(int)
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[2], colorbar=False)
    ax[2].set_title(f"Confusion matrix (threshold={thr:.2f})")
    plt.tight_layout(); plt.savefig(config.FIGS / "model_performance.png", dpi=130); plt.close()

    # Permutation importance on RAW columns (interpretable for HR)
    pi = permutation_importance(pipe, X_te, y_te, scoring="average_precision",
                                n_repeats=15, random_state=config.SEED)
    imp = (pd.DataFrame({"feature": X_te.columns, "importance": pi.importances_mean,
                         "std": pi.importances_std})
           .sort_values("importance", ascending=False))
    imp.to_csv(config.REPORTS / "feature_importance.csv", index=False)
    imp.head(15).iloc[::-1].plot.barh(x="feature", y="importance", legend=False, figsize=(8, 6),
                                      title="Top drivers (permutation importance, PR-AUC drop)")
    plt.tight_layout(); plt.savefig(config.FIGS / "feature_importance.png", dpi=130)
    print(imp.head(10))

    # Optional SHAP (works well for tree models):
    #   import shap; Xt = pipe[:-1].transform(X_te); ex = shap.TreeExplainer(pipe[-1]); shap.summary_plot(ex.shap_values(Xt), Xt)


if __name__ == "__main__":
    main()
