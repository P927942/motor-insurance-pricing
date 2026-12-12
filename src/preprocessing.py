"""Loading, cleaning, feature creation and train/test splitting.

Every function is small and does one thing, so you can read the file top to bottom.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Which columns each type of model uses
# ---------------------------------------------------------------------------
# Linear models (GLM): categories become 0/1 columns, numbers are scaled.
GLM_CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region", "DrivAgeBand", "VehAgeBand"]
GLM_NUMERIC = ["VehPower", "BonusMalus", "LogDensity"]

# Tree models (gradient boosting): they find non-linear effects by themselves,
# so they get the plain numbers instead of age bands.
TREE_CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]
TREE_NUMERIC = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "LogDensity"]

DRIVER_AGE_BINS = [17, 21, 25, 30, 40, 50, 60, 70, 100]
DRIVER_AGE_LABELS = ["18-21", "22-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"]
VEHICLE_AGE_BINS = [-1, 0, 1, 2, 5, 10, 15, 100]
VEHICLE_AGE_LABELS = ["0", "1", "2", "3-5", "6-10", "11-15", "16+"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_config():
    """Read configs/config.yaml."""
    with open(ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


def load_raw_data():
    """Read the two raw files. Returns (frequency, severity)."""
    freq = pd.read_csv(ROOT / "data" / "raw" / "freMTPL2freq.csv")
    sev = pd.read_csv(ROOT / "data" / "raw" / "freMTPL2sev.csv")
    freq["IDpol"] = freq["IDpol"].astype(int)  # IDpol is stored as a decimal number in the file
    return freq, sev


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def cap_features(df, config):
    """Limit extreme feature values (used for training data and for new policies)."""
    c = config["cleaning"]
    df = df.copy()
    df["VehAge"] = df["VehAge"].clip(upper=c["max_vehicle_age"])
    df["DrivAge"] = df["DrivAge"].clip(upper=c["max_driver_age"])
    df["BonusMalus"] = df["BonusMalus"].clip(upper=c["max_bonus_malus"])
    return df


def add_features(df):
    """Create the extra columns the models need."""
    df = df.copy()
    df["LogDensity"] = np.log(df["Density"])
    df["DrivAgeBand"] = pd.cut(df["DrivAge"], DRIVER_AGE_BINS, labels=DRIVER_AGE_LABELS).astype(str)
    df["VehAgeBand"] = pd.cut(df["VehAge"], VEHICLE_AGE_BINS, labels=VEHICLE_AGE_LABELS).astype(str)
    return df


def add_targets(df):
    """Add the two yearly rates the models learn.

    Frequency    = claims per year of exposure
    PurePremium  = claim cost per year of exposure
    """
    df = df.copy()
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["PurePremium"] = df["ClaimAmount"] / df["Exposure"]
    return df


def clean_data(freq, sev, config):
    """Turn the two raw files into one table with one row per policy.

    Returns the clean table and a small log that says what each step changed.
    """
    c = config["cleaning"]
    log = []

    def note(step, count, detail=""):
        log.append({"step": step, "rows_affected": int(count), "detail": detail})

    # 1. Severity rows that belong to a policy we do not have
    sev = sev.copy()
    orphan = ~sev["IDpol"].isin(freq["IDpol"])
    note("Drop severity rows of unknown policies", orphan.sum(),
         f"claim cost removed: {sev.loc[orphan, 'ClaimAmount'].sum():,.0f}")
    sev = sev[~orphan]

    # 2. Cap huge single claims
    too_big = sev["ClaimAmount"] > c["severity_cap"]
    cut = (sev.loc[too_big, "ClaimAmount"] - c["severity_cap"]).sum()
    note("Cap single claims", too_big.sum(),
         f"cap = {c['severity_cap']:,}; cost cut = {cut:,.0f} ({cut / sev['ClaimAmount'].sum():.1%} of total)")
    sev["ClaimAmount"] = sev["ClaimAmount"].clip(upper=c["severity_cap"])

    # 3. One row per policy: number of paid claims and their total cost
    per_policy = sev.groupby("IDpol")["ClaimAmount"].agg(PaidClaims="count", TotalAmount="sum")
    df = freq.merge(per_policy, on="IDpol", how="left")
    df[["PaidClaims", "TotalAmount"]] = df[["PaidClaims", "TotalAmount"]].fillna(0)

    # 4. Claim count = number of PAID claims (so frequency and severity talk about the same claims)
    df["ClaimNbOriginal"] = df["ClaimNb"]
    zero_pay = (df["ClaimNbOriginal"] > 0) & (df["PaidClaims"] == 0)
    note("Policies with claims in the frequency file but no severity record", zero_pay.sum(),
         "treated as zero-payout claims; ClaimNb is now the number of paid claims")

    too_many = df["PaidClaims"] > c["max_claim_count"]
    note("Cap the claim count", too_many.sum(), f"cap = {c['max_claim_count']}")
    average = df["TotalAmount"] / df["PaidClaims"].replace(0, np.nan)
    df["ClaimNb"] = df["PaidClaims"].clip(upper=c["max_claim_count"]).astype(int)
    df["ClaimAmount"] = (average * df["ClaimNb"]).fillna(0)  # keeps the average cost per claim unchanged

    # 5. Exposure
    too_long = df["Exposure"] > c["max_exposure"]
    note("Cap exposure", too_long.sum(), f"cap = {c['max_exposure']} year")
    df["Exposure"] = df["Exposure"].clip(upper=c["max_exposure"])

    # 6. Extreme feature values
    for column, key in [("VehAge", "max_vehicle_age"), ("DrivAge", "max_driver_age"),
                        ("BonusMalus", "max_bonus_malus")]:
        note(f"Cap {column}", (df[column] > c[key]).sum(), f"cap = {c[key]}")
    df = cap_features(df, config)

    df = df.drop(columns=["PaidClaims", "TotalAmount"])
    df = add_features(df)
    df = add_targets(df)
    return df, pd.DataFrame(log)


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def split_train_test(df, config):
    """Keep a final test set aside. The same seed always gives the same split."""
    train, test = train_test_split(
        df, test_size=config["split"]["test_size"],
        stratify=df["ClaimNb"] > 0, random_state=config["seed"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def add_folds(train, config):
    """Add a 'fold' column (0..4) for cross-validation. Every model uses the same folds."""
    train = train.copy()
    train["fold"] = -1
    skf = StratifiedKFold(n_splits=config["split"]["n_folds"], shuffle=True,
                          random_state=config["seed"])
    for fold, (_, valid_rows) in enumerate(skf.split(train, train["ClaimNb"] > 0)):
        train.loc[valid_rows, "fold"] = fold
    return train


def save_processed(train, test):
    folder = ROOT / "data" / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)


def load_processed(name):
    """name is 'train' or 'test'."""
    return pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")


# ---------------------------------------------------------------------------
# Model input builders
# ---------------------------------------------------------------------------
def make_glm_preprocessor(numeric=None, categorical=None):
    """One-hot encode the categories and scale the numbers (for linear models)."""
    numeric = GLM_NUMERIC if numeric is None else numeric
    categorical = GLM_CATEGORICAL if categorical is None else categorical
    return ColumnTransformer([
        ("categories", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
        ("numbers", StandardScaler(), numeric),
    ])


def make_tree_preprocessor(numeric=None, categorical=None):
    """Turn each category into an integer code (for tree models). Categories come first."""
    numeric = TREE_NUMERIC if numeric is None else numeric
    categorical = TREE_CATEGORICAL if categorical is None else categorical
    return ColumnTransformer([
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical),
        ("numbers", "passthrough", numeric),
    ])


def prepare_new_policy(inputs, config):
    """Turn a dictionary of policy details (from the app) into a model-ready row."""
    df = pd.DataFrame([inputs])
    df["Exposure"] = 1.0
    df = cap_features(df, config)
    return add_features(df)
