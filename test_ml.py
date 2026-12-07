
import pandas as pd
import os

def test_dataset_exists():
    assert os.path.exists("set4_delivery_status.csv")

def test_preprocessing():
    df = pd.read_csv("set4_delivery_status.csv")

    assert "delivery_status" in df.columns

    assert df["delivery_status"].str.lower().isin(
        ["on_time", "delayed"]
    ).all()

def test_training_script_exists():
    assert os.path.exists("train.py")
