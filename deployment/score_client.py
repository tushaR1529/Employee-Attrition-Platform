"""Thin client for the Watson Machine Learning scoring endpoint."""
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
_token = {"value": None, "exp": 0}


def get_token() -> str:
    if _token["value"] and time.time() < _token["exp"] - 60:
        return _token["value"]
    r = requests.post("https://iam.cloud.ibm.com/identity/token",
                      data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                            "apikey": os.environ["IBM_API_KEY"]},
                      headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
    r.raise_for_status()
    j = r.json()
    _token.update(value=j["access_token"], exp=j["expiration"])
    return _token["value"]


def score(df: pd.DataFrame, url: str | None = None) -> list[float]:
    """Return P(attrition) for each row of df (columns must match training features)."""
    url = url or os.environ["WML_SCORING_URL"]
    payload = {"input_data": [{"fields": list(df.columns),
                               "values": df.astype(object).where(df.notna(), None).values.tolist()}]}
    r = requests.post(url, json=payload, timeout=60,
                      headers={"Authorization": f"Bearer {get_token()}", "Content-Type": "application/json"})
    r.raise_for_status()
    preds = r.json()["predictions"][0]
    i = preds["fields"].index("probability")
    return [float(v[i][1]) for v in preds["values"]]      # probability of class 1 (leaves)


if __name__ == "__main__":
    import joblib
    from src import config
    from src.preprocess import load_data, split_xy
    X, _ = split_xy(load_data())
    print(score(X.head(3)))
