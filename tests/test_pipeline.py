import pandas as pd
from src.preprocess import build_preprocessor
from src.risk import risk_category
from tests.make_synthetic import make


def test_risk_bins():
    assert [risk_category(p) for p in (0.1, 0.4, 0.9)] == ["Low", "Medium", "High"]


def test_preprocessor_handles_unseen_category():
    d = make(200).drop(columns=["Attrition", "EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"])
    prep = build_preprocessor(d).fit(d)
    d2 = d.head(3).copy(); d2["Department"] = "NewDept"
    assert prep.transform(d2).shape[0] == 3
