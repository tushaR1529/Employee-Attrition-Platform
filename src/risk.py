import numpy as np
from . import config


def risk_category(p: float, bins=config.RISK_BINS) -> str:
    lo, hi = bins
    return "Low" if p < lo else ("Medium" if p < hi else "High")


def add_risk(prob) -> np.ndarray:
    return np.array([risk_category(p) for p in prob])
