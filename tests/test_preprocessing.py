import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import preprocessing as prep  # noqa: E402

CONFIG = prep.load_config()


def small_data():
    """Four policies: one without claims, one normal, one with 2 claims, one with a zero-payout claim."""
    freq = pd.DataFrame({
        "IDpol": [1, 2, 3, 4], "ClaimNb": [0, 1, 2, 1], "Exposure": [0.5, 1.5, 1.0, 1.0],
        "VehPower": [5, 6, 7, 8], "VehAge": [1, 2, 3, 80], "DrivAge": [30, 40, 50, 99],
        "BonusMalus": [50, 60, 70, 200], "VehBrand": ["B1"] * 4, "VehGas": ["Regular"] * 4,
        "Area": ["A"] * 4, "Density": [100, 200, 300, 400], "Region": ["Centre"] * 4})
    sev = pd.DataFrame({"IDpol": [2, 3, 3, 999], "ClaimAmount": [1000.0, 500.0, 700.0, 50.0]})
    return freq, sev


def test_exposure_is_capped_at_one_year():
    df, _ = prep.clean_data(*small_data(), CONFIG)
    assert df["Exposure"].max() == 1.0


def test_unknown_policies_in_severity_file_are_dropped():
    df, log = prep.clean_data(*small_data(), CONFIG)
    assert df["ClaimAmount"].sum() == 2200.0  # 1000 + 500 + 700, the 50 of policy 999 is gone
    assert log.loc[0, "rows_affected"] == 1


def test_claim_count_is_number_of_paid_claims():
    df = prep.clean_data(*small_data(), CONFIG)[0].set_index("IDpol")
    assert df.loc[2, "ClaimNb"] == 1
    assert df.loc[3, "ClaimNb"] == 2
    assert df.loc[4, "ClaimNb"] == 0          # the frequency file said 1, but nothing was paid
    assert df.loc[4, "ClaimNbOriginal"] == 1


def test_extreme_features_are_capped():
    df = prep.clean_data(*small_data(), CONFIG)[0].set_index("IDpol")
    assert df.loc[4, "VehAge"] == CONFIG["cleaning"]["max_vehicle_age"]
    assert df.loc[4, "DrivAge"] == CONFIG["cleaning"]["max_driver_age"]
    assert df.loc[4, "BonusMalus"] == CONFIG["cleaning"]["max_bonus_malus"]


def test_rates_use_exposure():
    df = prep.clean_data(*small_data(), CONFIG)[0].set_index("IDpol")
    assert df.loc[2, "Frequency"] == 1.0      # 1 claim in 1 year
    assert df.loc[2, "PurePremium"] == 1000.0


def test_split_and_folds_cover_every_row_once():
    freq, sev = small_data()
    big = pd.concat([freq.assign(IDpol=freq["IDpol"] + 10 * i) for i in range(50)])
    sev_big = pd.concat([sev.assign(IDpol=sev["IDpol"] + 10 * i) for i in range(50)])
    df = prep.clean_data(big, sev_big, CONFIG)[0]
    train, test = prep.split_train_test(df, CONFIG)
    train = prep.add_folds(train, CONFIG)
    assert len(train) + len(test) == len(df)
    assert set(train["fold"]) == set(range(CONFIG["split"]["n_folds"]))
    assert not set(train["IDpol"]) & set(test["IDpol"])
