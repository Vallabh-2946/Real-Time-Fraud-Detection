"""Model-backed transaction scoring and in-memory demonstration services."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import threading
import uuid

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


class ModelService:
    def __init__(self, artifact_path: Path | str | None = None):
        configured_path = artifact_path or os.environ.get("MODEL_PATH") or ROOT / "models" / "fraud_detector.joblib"
        self.artifact_path = Path(configured_path)
        if not self.artifact_path.is_absolute():
            self.artifact_path = ROOT / self.artifact_path
        self.bundle = None
        self.history: list[dict] = []
        self.inputs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def load(self):
        if not self.artifact_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {self.artifact_path}. "
                "Place data/creditcard.csv in the repository and run: py src/train_model.py"
            )
        try:
            bundle = joblib.load(self.artifact_path)
        except Exception as exc:
            raise ValueError(f"Could not load model artifact {self.artifact_path}: {exc}") from exc
        required = {"model", "scaler", "features", "threshold", "metadata", "simulation", "simulation_samples"}
        missing = required - set(bundle)
        if missing:
            raise ValueError(f"Model artifact is incomplete; missing keys: {sorted(missing)}")
        self.bundle = bundle
        return self

    def _ready(self):
        if self.bundle is None:
            self.load()
        return self.bundle

    def predict(self, transaction: dict, simulated: bool = False) -> dict:
        b = self._ready()
        features = b["features"]
        absent = [name for name in features if name not in transaction]
        extra = [name for name in transaction if name not in features and name not in {"transaction_id", "simulated"}]
        if absent or extra:
            raise ValueError(f"Feature mismatch; missing={absent}, unexpected={extra}")
        try:
            row = pd.DataFrame([{name: float(transaction[name]) for name in features}], columns=features)
        except (TypeError, ValueError) as exc:
            raise ValueError("Every model feature must be a finite numeric value") from exc
        if not np.isfinite(row.to_numpy()).all():
            raise ValueError("Feature values must be finite numeric values")
        if "Amount" in row and row.loc[0, "Amount"] < 0:
            raise ValueError("Amount cannot be negative")
        scaled = b["scaler"].transform(row)
        transaction_id = str(transaction.get("transaction_id") or uuid.uuid4().hex[:12])
        normalized = {name: float(row.loc[0, name]) for name in features}
        with self.lock:
            if transaction_id in self.inputs:
                if self.inputs[transaction_id] != normalized:
                    raise ValueError("transaction_id was already used with different feature values")
                return next(item.copy() for item in self.history if item["transaction_id"] == transaction_id)
        score = float(-b["model"].decision_function(scaled)[0])
        threshold = float(b["threshold"])
        high = float(b["metadata"].get("high_risk_threshold", threshold))
        risk = "HIGH RISK" if score >= high else "SUSPICIOUS" if score >= threshold else "NORMAL"
        result = {
            "transaction_id": transaction_id,
            "prediction": "ANOMALY" if score >= threshold else "INLIER",
            "anomaly_score": score,
            "risk_category": risk,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "processing_status": "processed",
            "simulated": bool(simulated or transaction.get("simulated", False)),
            "alert": score >= threshold,
            "amount": float(transaction.get("Amount", 0.0)),
        }
        with self.lock:
            if transaction_id in self.inputs:
                if self.inputs[transaction_id] != normalized:
                    raise ValueError("transaction_id was already used with different feature values")
                return next(item.copy() for item in self.history if item["transaction_id"] == transaction_id)
            self.inputs[transaction_id] = normalized
            self.history.insert(0, result)
            while len(self.history) > 500:
                removed = self.history.pop()
                self.inputs.pop(removed["transaction_id"], None)
        return result

    def batch(self, rows: list[dict]) -> list[dict]:
        if not isinstance(rows, list) or not rows:
            raise ValueError("transactions must be a non-empty list")
        if len(rows) > int(CONFIG["max_batch_size"]):
            raise ValueError(f"A batch may contain at most {CONFIG['max_batch_size']} transactions")
        # Validate the whole batch before mutating transaction history.
        batch_ids = {}
        for row in rows:
            self._validate(row)
            txid = row.get("transaction_id")
            if txid:
                values = {name: float(row[name]) for name in self.bundle["features"]}
                if txid in batch_ids and batch_ids[txid] != values:
                    raise ValueError("transaction_id is repeated with different feature values in this batch")
                batch_ids[txid] = values
                if txid in self.inputs and self.inputs[txid] != values:
                    raise ValueError("transaction_id was already used with different feature values")
        return [self.predict(row) for row in rows]

    def _validate(self, transaction):
        b = self._ready()
        if not isinstance(transaction, dict):
            raise ValueError("Each transaction must be a JSON object")
        txid = transaction.get("transaction_id")
        if txid is not None and (not isinstance(txid, str) or not txid.strip() or len(txid) > 128):
            raise ValueError("transaction_id must be a non-empty string of at most 128 characters")
        absent = [name for name in b["features"] if name not in transaction]
        extra = [name for name in transaction if name not in b["features"] and name not in {"transaction_id", "simulated"}]
        if absent or extra:
            raise ValueError(f"Feature mismatch; missing={absent}, unexpected={extra}")
        try:
            values = np.asarray([transaction[name] for name in b["features"]], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Every model feature must be numeric") from exc
        if not np.isfinite(values).all():
            raise ValueError("Feature values must be finite")
        if "Amount" in b["features"] and float(transaction["Amount"]) < 0:
            raise ValueError("Amount cannot be negative")

    def simulate(self, count=1, seed=None):
        b = self._ready()
        maximum = int(CONFIG["max_simulation_batch_size"])
        if not isinstance(count, int) or count < 1 or count > maximum:
            raise ValueError(f"count must be an integer from 1 to {maximum}")
        rng = np.random.default_rng(seed)
        stats = b["simulation"]
        pools = b["simulation_samples"]
        rows = []
        for _ in range(count):
            use_anomaly = bool(pools["high_anomaly"]) and rng.random() < float(CONFIG["simulation_anomaly_probability"])
            pool = pools["high_anomaly"] if use_anomaly else pools["normal"]
            if pool:
                source = pool[int(rng.integers(0, len(pool)))]
                jitter = float(CONFIG["simulation_jitter_fraction"])
                row = {name: float(np.clip(float(source[name]) + rng.normal(0, max(stats[name]["std"], 1e-9) * jitter),
                                           stats[name]["min"], stats[name]["max"])) for name in b["features"]}
            else:
                row = {name: float(np.clip(rng.normal(stats[name]["mean"], max(stats[name]["std"], 1e-9)),
                                           stats[name]["min"], stats[name]["max"])) for name in b["features"]}
            if "Amount" in row: row["Amount"] = max(0.0, row["Amount"])
            row["simulated"] = True
            rows.append(row)
        return [self.predict(row, simulated=True) for row in rows]

    def transactions(self):
        with self.lock:
            return list(self.history)

    def alerts(self):
        return [row for row in self.transactions() if row["alert"]]
