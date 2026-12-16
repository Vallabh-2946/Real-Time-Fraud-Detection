import joblib
import numpy as np
import pytest
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.service import ModelService
from app import create_app


@pytest.fixture
def service(tmp_path):
    features = ["Time", "Amount", "V1"]
    data = np.array([[0, 1, -1], [1, 2, 0], [2, 3, 1], [3, 4, 0], [4, 5, 2]], dtype=float)
    frame = pd.DataFrame(data, columns=features)
    scaler = StandardScaler().fit(frame)
    model = IsolationForest(n_estimators=8, contamination=.2, random_state=4).fit(scaler.transform(frame))
    artifact = tmp_path / "model.joblib"
    joblib.dump({"model": model, "scaler": scaler, "features": features,
        "threshold": 0.0, "metadata": {"high_risk_threshold": 0.2},
        "simulation": {name: {"mean": float(data[:, i].mean()), "std": float(data[:, i].std()),
                              "min": float(data[:, i].min()), "max": float(data[:, i].max())}
                       for i, name in enumerate(features)},
        "simulation_samples": {"normal": [{"Time": 1, "Amount": 2, "V1": 0}],
                               "high_anomaly": [{"Time": 4, "Amount": 5, "V1": 2}]}}, artifact)
    return ModelService(artifact).load()


def tx(**updates):
    row = {"Time": 1, "Amount": 10, "V1": .1}
    row.update(updates)
    return row


@pytest.fixture
def client(service):
    return create_app(service).test_client()
