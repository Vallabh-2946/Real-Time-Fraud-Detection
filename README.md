# Real-Time Fraud Detection Using Machine Learning

An academic demonstration of transaction anomaly detection with the existing Isolation Forest experiments, now integrated into a Flask API and browser dashboard. The system flags unusual transactions for review; it does not establish that a transaction is confirmed fraud and is not connected to a bank or payment gateway.

## Problem and objectives

Card transaction fraud is rare, so overall accuracy can hide missed fraud. This project explores the Kaggle Credit Card Fraud Detection dataset, preserves the baseline and validation-threshold-tuned Isolation Forest experiments, evaluates them on a stratified held-out set, and serves the tuned model for transaction scoring.

## Dataset

Use the Kaggle [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Place `creditcard.csv` at `data/creditcard.csv`; it is intentionally excluded from Git. The commonly published dataset has 284,807 records, 30 input columns (Time, Amount, V1–V28), and a Class target, but this checkout does not contain the dataset. The training script checks the actual local file and reports observed counts. See [data/README.md](data/README.md).

## Architecture and workflow

```mermaid
flowchart LR
  A[Transaction JSON or simulator] --> B[Feature and value validation]
  B --> C[Saved feature order]
  C --> D[Training-fitted StandardScaler]
  D --> E[Trained Isolation Forest]
  E --> F[Anomaly score]
  F --> G[Validation-selected threshold]
  G --> H[Risk tier and alert]
  H --> I[In-memory history]
  I --> J[Dashboard API polling]
  K[Held-out test evaluation] --> L[CSV, reports and charts]
  L --> M[Metrics API]
  M --> J
```

The repository’s EDA scripts and reports are retained. The tuned experiment makes a separate train/validation split and fits its scaler on subtraining rows only; inference loads that exact scaler, feature sequence, model, and threshold from `models/fraud_detector.joblib`. `config.json` controls reproducible training and simulator/API limits. The Isolation Forest anomaly score is `-decision_function`: higher scores are more unusual. It is not a calibrated probability. `NORMAL`, `SUSPICIOUS`, and `HIGH RISK` are threshold severity labels, not confirmed fraud decisions. High risk is a separately documented score tier.

## Technology

Python, pandas, NumPy, scikit-learn, joblib, Matplotlib, Flask, pytest, and a responsive HTML/JavaScript dashboard with Chart.js.

## Current model results

The Review 3 build was trained and evaluated on 284,807 rows with 492 fraud labels. Test results are generated in `reports/model_comparison.csv`: baseline Precision 0.2804, Recall 0.3061, F1 0.2927, PR-AUC 0.1717, ROC-AUC 0.9539; tuned Precision 0.2162, Recall 0.3265, F1 0.2602, PR-AUC 0.1553, ROC-AUC 0.9550. The tuned model detected 32 of 98 test fraud labels (66 missed) and generated 116 false alarms. See `reports/performance_evaluation.md` for confusion counts and figures. These are held-out dataset results, not calibrated probabilities or live banking results.

The repository includes compact trained model bundles (tuned serving model and baseline model), generated metrics, and figures, so the app can start from a fresh clone without the raw dataset. The raw CSV remains excluded. To reproduce the artifacts, install dependencies, place the Kaggle CSV at `data/creditcard.csv`, and run `py src/train_model.py`.

Accuracy alone is inadequate under severe class imbalance: predicting every transaction as genuine can exceed 99.8% accuracy while catching no fraud. Review precision, recall, F1, PR-AUC, ROC-AUC, confusion counts, FPR, and FNR together. PR-AUC emphasizes positive-class retrieval under imbalance.

## Install and run on Windows

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py app.py
```

The repository contains the trained artifact and generated metrics, so the app starts without the raw dataset. Open <http://127.0.0.1:5000>. Set `HOST` or `PORT` to override the local development defaults. The simulator perturbs empirical feature vectors from the training partition and intentionally oversamples rows the trained detector itself scored as anomalous (20% by default) so the alert flow can be demonstrated. Predictions remain actual model outputs; simulated anomalies are not confirmed fraud. Transaction history is in memory and resets on restart.

## Deploy on Render

The Flask app serves both the dashboard and API from one service. The frontend uses same-origin relative API paths, so it needs no separate static host or permissive CORS configuration. The repository includes a Render Blueprint in `render.yaml` with Python 3.12.16, the tracked trained model, a health check at `/api/health`, and Gunicorn as the production server.

1. Sign in to Render and choose **New + → Blueprint**.
2. Connect `Vallabh-2946/Real-Time-Fraud-Detection` and select the `main` branch.
3. Review the service settings from `render.yaml`, then apply the Blueprint.
4. Wait for the first deploy and its `/api/health` check to succeed. Render then shows the public `onrender.com` URL; open it to use the dashboard.

The Blueprint is deployed on Render's Free plan for this academic demonstration. The public dashboard is live at **[https://real-time-fraud-detection-0oiy.onrender.com](https://real-time-fraud-detection-0oiy.onrender.com)**. The API uses the same base URL (for example, [`/api/health`](https://real-time-fraud-detection-0oiy.onrender.com/api/health)). The successful deployment was verified with the dashboard and all documented GET/POST API routes. Render spins a Free web service down after 15 minutes without incoming traffic; waking it can take about a minute, and local transaction history is lost when the service restarts. Commits pushed to `main` trigger automatic deploys through the connected Blueprint.

### Environment variables

| Variable | Default / Render value | Purpose |
|---|---|---|
| `HOST` | `127.0.0.1` locally; `0.0.0.0` on Render | Interface for the web server to bind |
| `PORT` | `5000` locally; supplied by Render | HTTP port |
| `MODEL_PATH` | `models/fraud_detector.joblib` | Repo-relative or absolute path to the trained serving bundle |
| `PYTHON_VERSION` | `3.12.16` in `render.yaml` | Python runtime used for the compatible serialized model |

Render provides `PORT`; do not set a conflicting custom value. The model bundle is committed in the repository, so no dataset download or secret is needed at deploy time. If you retrain it, keep the pinned scikit-learn dependency compatible with the serialized artifact.

## API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Model availability and metadata |
| `GET /api/config` | Feature order and score thresholds |
| `POST /api/predict` | Score one transaction with all model features |
| `POST /api/predict/batch` | Score up to 500 transactions: `{"transactions":[{...}]}` |
| `POST /api/simulate` | Score 1–100 bounded synthetic rows: `{"count":10}` |
| `GET /api/transactions` | Recent in-memory scoring history |
| `GET /api/alerts` | Scored rows at or above the suspicious threshold |
| `GET /api/metrics` | Held-out evaluation metrics from generated CSV |

Prediction output includes transaction ID, `ANOMALY`/`INLIER`, anomaly score, risk category, UTC timestamp, processing status, simulated marker, and alert flag. Inputs require finite numeric values for every saved feature. Negative Amount is rejected. Batch input validates all rows before adding any to history.

## Testing and reports

Run `py -m pytest -q`. Tests cover model loading/inference, repeatability, validation, threshold tiers, batch atomic validation, simulator labeling, API routes, request limits, and dashboard serving. The deployment update passed 21 tests using Python 3.12.16; see [reports/testing_report.md](reports/testing_report.md) for detailed results. Training generates:

- `reports/model_comparison.csv`
- `reports/performance_evaluation.md`
- `reports/result_analysis.md`
- `reports/figures/` (confusion matrices, PR/ROC, comparison, class, amount, and score plots)

Additional architecture and Review 3 materials are in [reports/system_architecture.md](reports/system_architecture.md) and `docs/`.

## Limitations and future work

Isolation Forest detects unusual patterns, not confirmed fraud. The static anonymized dataset does not provide customer/device/network context; its threshold is sensitive to validation data. The current in-memory history is not durable or multi-user. The public demonstration has no user authentication, persistent storage, or abuse-rate limiting; do not send real cardholder data. Synthetic sampling is illustrative. Future work should add temporal and entity context, conduct time-aware validation, compare supervised methods using identical splits, evaluate drift and operating-cost trade-offs, add durable storage/authentication, and benchmark load before making deployment claims.
