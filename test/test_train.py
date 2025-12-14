import pandas as pd
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "iris.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"


def test_data_loading():
    df = pd.read_csv(DATA_PATH)
    assert df.shape[0] > 0
    assert "Species" in df.columns


def test_model_training():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Species"])
    y = df["Species"]

    assert X.shape[1] >= 4
    assert len(y) == len(X)


def test_model_output_shape():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Species"])

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    sample = X.iloc[0].values.reshape(1, -1)
    preds = model.predict(sample)

    assert preds.shape == (1,)
