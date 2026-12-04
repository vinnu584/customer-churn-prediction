"""Load and prepare the IBM Telco Customer Churn dataset."""

import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
SOURCE_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "n_services"]
BINARY = ["SeniorCitizen", "is_male", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORICAL = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
    "tenure_group",
]
SERVICES = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCE_URL, path)
    return pd.read_csv(path)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean types and add a few business features."""
    df = df.copy()
    # TotalCharges is blank for 11 brand-new customers (tenure 0): they have been billed nothing yet
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip().replace("", "0"))
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = (df[col] == "Yes").astype(int)
    df["is_male"] = (df["gender"] == "Male").astype(int)
    if TARGET in df:
        df[TARGET] = (df[TARGET] == "Yes").astype(int)

    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["n_services"] = sum((df[c] == "Yes") | (df[c] == 1) for c in SERVICES)
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=[-1, 6, 12, 24, 48, 72], labels=["00-06m", "07-12m", "13-24m", "25-48m", "49-72m"]
    ).astype(str)
    return df


def load() -> pd.DataFrame:
    return prepare(load_raw())


FEATURES = NUMERIC + BINARY + CATEGORICAL
