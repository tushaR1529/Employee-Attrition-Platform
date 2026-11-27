"""Bayesian classification + discriminant analysis with assumption checks.
Run: python -m src.bayesian_da [--pymc]
"""
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .preprocess import load_data, split_xy


def box_m(Xn: np.ndarray, y: np.ndarray) -> dict:
    """Box's M test for equality of covariance matrices (LDA assumes equal, QDA doesn't)."""
    classes = np.unique(y); k, p = len(classes), Xn.shape[1]
    n = np.array([(y == c).sum() for c in classes]); N = n.sum()
    covs = [np.cov(Xn[y == c], rowvar=False) + 1e-6 * np.eye(p) for c in classes]
    pooled = sum((ni - 1) * S for ni, S in zip(n, covs)) / (N - k)
    M = (N - k) * np.linalg.slogdet(pooled)[1] - sum((ni - 1) * np.linalg.slogdet(S)[1] for ni, S in zip(n, covs))
    c = (np.sum(1 / (n - 1)) - 1 / (N - k)) * (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))
    chi2, df = M * (1 - c), p * (p + 1) * (k - 1) / 2
    return {"M": float(M), "chi2": float(chi2), "df": float(df), "p_value": float(stats.chi2.sf(chi2, df))}


def normality_report(Xn: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for col in Xn.columns:
        for c in (0, 1):
            v = Xn.loc[y == c, col]
            rows.append({"feature": col, "class": c, "shapiro_p": stats.shapiro(v.sample(min(len(v), 500), random_state=0))[1],
                         "skew": stats.skew(v)})
    r = pd.DataFrame(rows)
    r["normal_at_5pct"] = r.shapiro_p > 0.05
    return r


def naive_bayes_demo(Xn: pd.DataFrame, y: pd.Series) -> dict:
    """Show Bayes' theorem by hand: posterior ∝ prior × Π likelihood, and verify against sklearn."""
    Xs = StandardScaler().fit_transform(Xn)
    nb = GaussianNB().fit(Xs, y)
    x = Xs[0]
    log_post = np.log(nb.class_prior_) + np.array(
        [stats.norm.logpdf(x, nb.theta_[i], np.sqrt(nb.var_[i])).sum() for i in range(2)])
    manual = np.exp(log_post - log_post.max()); manual /= manual.sum()
    return {"priors": nb.class_prior_.tolist(), "manual_posterior": manual.tolist(),
            "sklearn_posterior": nb.predict_proba(x.reshape(1, -1))[0].tolist()}


def cv_scores(model, X, y) -> dict:
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    r = cross_validate(model, X, y, cv=cv, scoring=["recall", "f1", "roc_auc", "average_precision"])
    return {m: float(r[f"test_{m}"].mean()) for m in ["recall", "f1", "roc_auc", "average_precision"]}


def bayesian_logreg(X: pd.DataFrame, y: pd.Series):
    """Bayesian logistic regression (PyMC): posterior + 94% credible intervals for coefficients."""
    import arviz as az
    import pymc as pm
    feats = ["MonthlyIncome", "Age", "JobSatisfaction", "YearsAtCompany", "DistanceFromHome",
             "EnvironmentSatisfaction", "WorkLifeBalance", "NumCompaniesWorked", "TotalWorkingYears"]
    Z = X[feats].copy(); Z["OverTime"] = (X["OverTime"] == "Yes").astype(int)
    Zs = ((Z - Z.mean()) / Z.std()).values
    with pm.Model():
        a = pm.Normal("alpha", 0, 2.5)
        b = pm.Normal("beta", 0, 1, shape=Zs.shape[1])        # weakly informative prior
        pm.Bernoulli("y", logit_p=a + pm.math.dot(Zs, b), observed=y.values)
        idata = pm.sample(1000, tune=1000, chains=2, target_accept=0.9, random_seed=config.SEED, progressbar=False)
    summ = az.summary(idata, var_names=["alpha", "beta"], hdi_prob=0.94)
    summ.index = ["intercept"] + list(Z.columns)
    summ.to_csv(config.REPORTS / "bayesian_logreg_summary.csv")
    az.plot_forest(idata, var_names=["beta"], combined=True, hdi_prob=0.94)
    plt.savefig(config.FIGS / "bayes_forest.png", dpi=130, bbox_inches="tight")
    print(summ[["mean", "hdi_3%", "hdi_97%"]])


def main(use_pymc=False):
    df = load_data(); X, y = split_xy(df)
    Xn = X.select_dtypes(include="number")
    out = {"box_m": box_m(Xn.values, y.values)}
    norm = normality_report(Xn, y)
    out["pct_features_normal"] = float(norm.normal_at_5pct.mean())
    out["naive_bayes_demo"] = naive_bayes_demo(Xn, y)
    out["cv"] = {
        "LDA": cv_scores(make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")), Xn, y),
        "QDA": cv_scores(make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=0.7)), Xn, y),
        "GaussianNB": cv_scores(make_pipeline(StandardScaler(), GaussianNB()), Xn, y)}
    (config.REPORTS / "discriminant_bayes.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("\nInterpretation: Box's M p < 0.05 => equal-covariance assumption (LDA) violated; "
          "few features are normal => discriminant results are an approximation. Report this.")

    lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=1)).fit(Xn, y)
    z = lda.transform(Xn)[:, 0]
    plt.figure(figsize=(7, 4))
    plt.hist(z[y == 0], bins=40, alpha=.6, label="Stayed"); plt.hist(z[y == 1], bins=40, alpha=.6, label="Left")
    plt.title("LDA projection: class separation"); plt.legend()
    plt.savefig(config.FIGS / "lda_projection.png", dpi=130, bbox_inches="tight")

    if use_pymc:
        bayesian_logreg(X, y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pymc", action="store_true")
    main(ap.parse_args().pymc)
