"""Automated retraining / champion-challenger promotion. Run as a Watson Studio Job (script or notebook).

Flow: load latest data -> (optional drift check) -> train challenger -> score the CURRENT deployed
champion and the challenger on the same hold-out -> promote only if challenger PR-AUC is better.
"""
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from src import config
from src.preprocess import load_data, split_xy
from src.train import get_models, tune_threshold
from deployment.deploy_model import make_client, store_model
from deployment.score_client import score

MIN_GAIN = float(os.getenv("MIN_GAIN", "0.0"))
PSI_LIMIT = float(os.getenv("PSI_LIMIT", "0.2"))


def psi(ref: pd.Series, new: pd.Series, bins=10) -> float:
    """Population Stability Index for one numeric feature (>0.2 = significant drift)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    n = np.histogram(np.clip(new, edges[0], edges[-1]), edges)[0] / len(new) + 1e-6
    return float(np.sum((n - r) * np.log(n / r)))


def drift_report(ref: pd.DataFrame, new: pd.DataFrame) -> dict:
    return {c: psi(ref[c], new[c]) for c in ref.select_dtypes("number").columns}


def main():
    df = load_data(os.getenv("DATA_PATH"))                       # in Watson Studio: path of project data asset
    X, y = split_xy(df)
    X_tr, X_ho, y_tr, y_ho = train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.SEED)

    metrics_file = config.REPORTS / "metrics.json"
    best_name = json.loads(metrics_file.read_text())["best_model"] if metrics_file.exists() \
        else os.getenv("MODEL_NAME", "Gradient Boosting")
    challenger = get_models(X_tr)[best_name].fit(X_tr, y_tr)
    ch_score = average_precision_score(y_ho, challenger.predict_proba(X_ho)[:, 1])

    try:
        champ_score = average_precision_score(y_ho, score(X_ho))
    except Exception as e:                                        # no champion yet
        print("No champion scored:", e); champ_score = -1.0

    promote = ch_score > champ_score + MIN_GAIN
    summary = {"time": datetime.utcnow().isoformat(), "model": best_name,
               "challenger_pr_auc": ch_score, "champion_pr_auc": champ_score, "promoted": promote}

    if promote:
        client = make_client()
        thr = tune_threshold(get_models(X)[best_name], X, y)
        final = get_models(X)[best_name].fit(X, y)                # refit on all data
        model_id = store_model(client, final, X, y, custom={"threshold": thr, "pr_auc": ch_score})
        dm = client.deployments.ConfigurationMetaNames
        client.deployments.update(os.environ["WML_DEPLOYMENT_ID"], changes={dm.ASSET: {"id": model_id}})
        summary["new_model_id"] = model_id
    print(json.dumps(summary, indent=2))
    (config.REPORTS / "last_retrain.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
