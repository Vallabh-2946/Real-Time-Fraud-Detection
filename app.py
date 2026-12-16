"""Flask API and static dashboard for the fraud detection demonstration."""
from __future__ import annotations
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_file

from src.service import ModelService, ROOT


def create_app(service=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    scorer = service or ModelService()
    app.extensions["fraud_service"] = scorer

    @app.get("/")
    def dashboard():
        return send_file(ROOT / "index.html")

    @app.get("/api/health")
    def health():
        try:
            scorer._ready()
            return jsonify({"status": "ok", "model_loaded": True, "model": scorer.bundle["metadata"]})
        except (FileNotFoundError, ValueError, OSError) as exc:
            return jsonify({"status": "model_unavailable", "model_loaded": False, "error": str(exc)}), 503

    @app.post("/api/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object"}), 400
        try:
            return jsonify(scorer.predict(body))
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/predict/batch")
    def predict_batch():
        body = request.get_json(silent=True)
        rows = body.get("transactions") if isinstance(body, dict) else None
        try:
            return jsonify({"results": scorer.batch(rows)})
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/transactions")
    def transactions():
        return jsonify({"transactions": scorer.transactions()})

    @app.get("/api/alerts")
    def alerts():
        return jsonify({"alerts": scorer.alerts()})

    @app.get("/api/metrics")
    def metrics():
        try:
            scorer._ready()
        except (FileNotFoundError, ValueError, OSError) as exc:
            return jsonify({"error": str(exc)}), 503
        path = ROOT / "reports" / "model_comparison.csv"
        if not path.exists():
            return jsonify({"error": "Evaluation metrics are unavailable; run py src/train_model.py with the dataset installed."}), 503
        try:
            frame = pd.read_csv(path)
            if frame.empty:
                return jsonify({"error": "Evaluation metrics file contains no verified model rows; run py src/train_model.py."}), 503
            frame = frame.astype(object).where(pd.notna(frame), None)
            rows = frame.to_dict(orient="records")
            curves_path = ROOT / "reports" / "curves.json"
            import json
            curves = json.loads(curves_path.read_text(encoding="utf-8")) if curves_path.is_file() else {}
        except Exception as exc:
            return jsonify({"error": f"Could not read evaluation metrics: {exc}"}), 500
        return jsonify({"source": "reports/model_comparison.csv", "models": rows, "curves": curves})

    @app.get("/api/config")
    def config():
        try:
            b = scorer._ready()
            return jsonify({"features": b["features"], "threshold": b["threshold"],
                            "high_risk_threshold": b["metadata"].get("high_risk_threshold", b["threshold"]),
                            "simulation": b["simulation"]})
        except (FileNotFoundError, ValueError, OSError) as exc:
            return jsonify({"error": str(exc)}), 503

    @app.post("/api/simulate")
    def simulate():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify({"results": scorer.simulate(body.get("count", 1), body.get("seed"))})
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
