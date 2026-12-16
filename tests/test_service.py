import pytest
import numpy as np
from tests.conftest import tx


def test_model_load_and_deterministic_prediction(service):
    first, second = service.predict(tx()), service.predict(tx())
    assert first["anomaly_score"] == second["anomaly_score"]
    assert first["prediction"] in {"ANOMALY", "INLIER"}
    assert first["processing_status"] == "processed"


def test_threshold_tiers(service):
    assert service.bundle["threshold"] == 0
    assert service.bundle["metadata"]["high_risk_threshold"] > service.bundle["threshold"]


def test_threshold_classification_boundaries(service):
    class Scores:
        def __init__(self): self.values = iter([-.19, -.2, -.3])
        def decision_function(self, _): return np.array([next(self.values)])
    service.bundle["model"] = Scores()
    service.bundle["threshold"] = .2
    service.bundle["metadata"]["high_risk_threshold"] = .3
    assert service.predict(tx(transaction_id="n"))["risk_category"] == "NORMAL"
    assert service.predict(tx(transaction_id="s"))["risk_category"] == "SUSPICIOUS"
    assert service.predict(tx(transaction_id="h"))["risk_category"] == "HIGH RISK"


@pytest.mark.parametrize("row", [tx(Amount=-1), tx(V1=float("nan")), tx(V1="bad")])
def test_reject_invalid_values(service, row):
    with pytest.raises(ValueError): service.predict(row)


def test_missing_and_extra_features_rejected(service):
    with pytest.raises(ValueError, match="missing"): service.predict({"Time": 1, "Amount": 1})
    with pytest.raises(ValueError, match="unexpected"): service.predict(tx(Class=0))


def test_batch_and_history(service):
    results = service.batch([tx(), tx(Amount=20)])
    assert len(results) == 2 and len(service.transactions()) == 2


def test_duplicate_transaction_id_is_idempotent(service):
    row = tx(transaction_id="same-id")
    first = service.predict(row)
    second = service.predict(row)
    assert first == second
    assert len(service.transactions()) == 1
    with pytest.raises(ValueError, match="already used"):
        service.predict(tx(transaction_id="same-id", Amount=11))


def test_batch_is_validated_before_history_changes(service):
    with pytest.raises(ValueError): service.batch([tx(), {"Time": 1}])
    assert service.transactions() == []


def test_conflicting_duplicate_ids_in_batch_are_atomic(service):
    with pytest.raises(ValueError, match="different feature values"):
        service.batch([tx(transaction_id="dup"), tx(transaction_id="dup", Amount=99)])
    assert service.transactions() == []


def test_simulator_marks_generated_rows(service):
    outputs = service.simulate(3, seed=10)
    assert len(outputs) == 3 and all(x["simulated"] for x in outputs)


def test_artifact_missing_is_actionable(tmp_path):
    from src.service import ModelService
    with pytest.raises(FileNotFoundError, match="py src/train_model.py"):
        ModelService(tmp_path / "absent.joblib").load()
