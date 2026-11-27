#!/usr/bin/env bash
# Suggested commit history. Run step by step, not all at once; commit as you actually finish each piece.
git init && git checkout -b main
git add .gitignore requirements.txt README.md && git commit -m "chore: project scaffold"
git checkout -b eda        && git add src/preprocess.py src/eda.py   && git commit -m "feat: preprocessing + EDA"            && git checkout main && git merge --no-ff eda -m "merge eda"
git checkout -b modeling   && git add src/train.py src/risk.py       && git commit -m "feat: model comparison (ML, MLP, NB, LDA/QDA)"
git add src/bayesian_da.py && git commit -m "feat: Bayesian + discriminant analysis with assumption checks"
git add src/evaluate.py    && git commit -m "feat: evaluation plots and permutation importance" && git checkout main && git merge --no-ff modeling -m "merge modeling" && git tag v1.0-model
git checkout -b deployment && git add deployment/deploy_model.py deployment/score_client.py docs/api_docs.md && git commit -m "feat: WML deployment + scoring client + API docs"
git add deployment/retrain_job.py && git commit -m "feat: champion-challenger retraining job" && git checkout main && git merge --no-ff deployment -m "merge deployment"
git checkout -b dashboard  && git add dashboard/ && git commit -m "feat: Streamlit HR dashboard" && git checkout main && git merge --no-ff dashboard -m "merge dashboard"
git add tests docs notebooks && git commit -m "docs: report, deck outline, tests" && git tag v1.0-final
