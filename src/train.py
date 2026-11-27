"""Compare classical ML, neural network, Bayesian and discriminant models; save the best pipeline.
Run: python -m src.train
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocess import (build_numeric_preprocessor, build_preprocessor, get_split,
                         load_data, split_xy)
from .risk import add_risk

S = config.SEED


def get_models(X: pd.DataFrame) -> dict:
    """All candidates as full pipelines (preprocessing + estimator) so they can be deployed as-is.
    class_weight='balanced' handles imbalance where supported (keeps the artifact free of
    imblearn, which the Watson runtime may not ship). Threshold tuning handles the rest."""
    full = lambda clf: Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
    num = lambda clf: Pipeline([("prep", build_numeric_preprocessor(X)), ("clf", clf)])
    return {
        "Logistic Regression": full(LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5, random_state=S)),
        "Decision Tree": full(DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=S)),
        "Random Forest": full(RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=S)),
        "Gradient Boosting": full(GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=S)),
        "Neural Network (MLP)": full(MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True,
                                                   validation_fraction=0.15, max_iter=600, random_state=S)),
        "Gaussian Naive Bayes": full(GaussianNB()),
        "LDA (numeric)": num(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "QDA (numeric, regularised)": num(QuadraticDiscriminantAnalysis(reg_param=0.7)),
    }


SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def compare(models, X, y) -> pd.DataFrame:
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=S)
    rows = []
    for name, pipe in models.items():
        r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=1)
        row = {"model": name}
        for m in SCORING:
            row[m] = r[f"test_{m}"].mean()
            row[f"{m}_std"] = r[f"test_{m}"].std()
        rows.append(row)
        print(f"{name:30s} PR-AUC={row['pr_auc']:.3f} ROC-AUC={row['roc_auc']:.3f} "
              f"Recall={row['recall']:.3f} F1={row['f1']:.3f}")
    return pd.DataFrame(rows).sort_values(config.SELECTION_METRIC, ascending=False)


def tune_threshold(pipe, X, y, beta=config.THRESHOLD_BETA) -> float:
    """Pick the probability cut-off that maximises F-beta on out-of-fold predictions."""
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=S)
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    fb = (1 + beta**2) * prec[:-1] * rec[:-1] / np.maximum(beta**2 * prec[:-1] + rec[:-1], 1e-9)
    return float(thr[np.argmax(fb)])


def test_metrics(pipe, X_te, y_te, thr) -> dict:
    p = pipe.predict_proba(X_te)[:, 1]
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
            "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
            "f2": fbeta_score(y_te, pred, beta=2), "roc_auc": roc_auc_score(y_te, p),
            "pr_auc": average_precision_score(y_te, p)}


def main():
    X_tr, X_te, y_tr, y_te = get_split()
    models = get_models(X_tr)

    results = compare(models, X_tr, y_tr)
    results.to_csv(config.REPORTS / "model_comparison.csv", index=False)

    best_name = results.iloc[0]["model"]
    best = models[best_name]
    thr = tune_threshold(best, X_tr, y_tr)
    best.fit(X_tr, y_tr)
    metrics = {"best_model": best_name, "threshold": thr, "selection_metric": config.SELECTION_METRIC,
               "cv": results.iloc[0][list(SCORING)].astype(float).to_dict(),
               "test": {k: float(v) for k, v in test_metrics(best, X_te, y_te, thr).items()}}
    (config.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nBest:", best_name, "| threshold:", round(thr, 3), "\nTest:", metrics["test"])

    # Final artifact: refit on ALL data for production
    joblib.dump({"pipeline": best.fit(*split_xy(load_data())), "threshold": thr, "name": best_name,
                 "columns": list(X_tr.columns)}, config.MODEL_PATH)

    # Out-of-fold risk scores for every employee (honest probabilities for the dashboard)
    df = load_data(); X, y = split_xy(df)
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=S)
    df["attrition_prob"] = cross_val_predict(models[best_name], X, y, cv=cv, method="predict_proba")[:, 1]
    df["risk"] = add_risk(df["attrition_prob"])
    df.to_csv(config.PROCESSED / "predictions.csv", index=False)
    print("Saved model, metrics, predictions.")


if __name__ == "__main__":
    main()
