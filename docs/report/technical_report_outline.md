# Final Technical Report: Outline (≈ 20-25 pages)
1. **Introduction**: business problem, cost of attrition, objectives, scope.
2. **Data & EDA**: schema, cleaning (dropped constant/ID cols), target imbalance (~16%), key plots (`reports/figures/eda_*.png`).
3. **Methodology**: leakage-safe pipeline, stratified 80/20 split + 5-fold CV, imbalance handling, metrics (PR-AUC, recall, F1, ROC-AUC), threshold tuning (F2).
4. **Models**: classical (LR, DT, RF, GB); neural net (MLP: architecture, early stopping, tuning); Bayesian (Bayes' theorem, priors, likelihoods, naive independence, Bayesian logistic regression credible intervals); discriminant (LDA/QDA, Box's M, normality, when NOT appropriate).
5. **Results**: `reports/model_comparison.csv` table, NN vs classical discussion, selected model + justification, threshold/cost trade-off, permutation importance/SHAP.
6. **Deployment architecture**: diagram, Watson Studio project, deployment space, WML online deployment, security.
7. **REST API**: summary + link to `docs/api_docs.md`.
8. **MLOps**: retraining job, champion-challenger rule, drift (PSI), schedule, screenshots.
9. **Dashboard**: screenshots of each page, KPI definitions, limitation about missing time dimension.
10. **Ethics & limitations**: bias/fairness, privacy, non-punitive use, small data, dataset is synthetic/public.
11. **Conclusion & future work**.
12. **Appendix**: hyper-parameters, extra plots, repo guide, git history summary.
