import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

TARGET = "Attrition"
ID_COL = "EmployeeNumber"
CONSTANT_COLS = ["EmployeeCount", "StandardHours", "Over18"]


def load_data(path=None) -> pd.DataFrame:
    """Load raw CSV, drop constant columns, encode target as 0/1 (ID kept for the dashboard)."""
    df = pd.read_csv(path or config.RAW_DATA)
    df = df.drop(columns=[c for c in CONSTANT_COLS if c in df.columns])
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=[c for c in (TARGET, ID_COL) if c in df.columns])
    return X, df[TARGET]


def get_split(path=None):
    df = load_data(path)
    X, y = split_xy(df)
    return train_test_split(X, y, test_size=config.TEST_SIZE,
                            stratify=y, random_state=config.SEED)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numerics + one-hot categoricals. Lives INSIDE the pipeline -> no leakage."""
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])


def build_numeric_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Numeric-only preprocessing, used for discriminant analysis."""
    num = X.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([("num", StandardScaler(), num)], remainder="drop")
