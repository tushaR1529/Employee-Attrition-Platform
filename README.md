# Employee Attrition Analytics Platform

End-to-end HR analytics: EDA → model comparison (classical ML vs neural network vs Bayesian vs discriminant)
→ deployment on IBM Watson Machine Learning → REST scoring API → automated retraining job → Streamlit dashboard.

```
HR data ─► src/ (preprocess, train, evaluate) ─► best sklearn Pipeline
                                                   │
                      Watson Studio project ◄──────┤ deployment/deploy_model.py
                      (notebook + Job schedule)    ▼
                       retrain_job.py ───► WML Deployment Space ─► online deployment (REST)
                                                                         │
                                       dashboard/app.py ◄── score_client.py
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # fill IBM credentials later
# put the Kaggle "IBM HR Analytics Employee Attrition & Performance" CSV into data/raw/
python -m src.eda                          # EDA figures  -> reports/figures
python -m src.train                        # compare 8 models, save best -> models/, reports/
python -m src.bayesian_da [--pymc]         # Naive Bayes demo, Box's M, LDA/QDA, Bayesian logistic reg
python -m src.evaluate                     # ROC/PR/confusion + permutation importance
streamlit run dashboard/app.py             # dashboard (works locally before Watson is set up)
pytest -q tests                            # smoke tests
```
`tests/make_synthetic.py` creates a fake dataset with the same schema, for CI only. Do not report results from it.

## Deploy to IBM Watson
1. IBM Cloud → create **Watson Studio** + **Watson Machine Learning** (watsonx.ai runtime) instances; create a **Project** and a **Deployment Space**; create an API key. Fill `.env`.
2. `python -m src.train` then `python -m deployment.deploy_model` (prints scoring URL → paste into `.env`).
3. Test: `python -m deployment.score_client` or the curl example in `docs/api_docs.md`.
4. Retraining job: in Watson Studio project upload `src/`, `deployment/`, the data asset; create a **Job** from `deployment/retrain_job.py` (needs an environment with the requirements installed), set env vars (`IBM_API_KEY`, `WML_*`, `DATA_PATH`), and add a **schedule** (e.g. weekly). Screenshot the job config and run history for the report.

Sklearn/Python versions in `requirements.txt` must match the Watson software specification you choose (`client.software_specifications.list()`), otherwise the deployed pickle may fail to load.

## Repo layout
`src/` core ML · `deployment/` Watson scripts · `dashboard/` Streamlit · `docs/` report, API docs, slides · `notebooks/` narrative notebooks · `tests/`

## Ethics
Scores support supportive retention conversations only. They must not be used for punitive decisions. Audit performance across gender/age groups before any real use.
