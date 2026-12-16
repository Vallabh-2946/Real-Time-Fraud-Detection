# Testing report

## Execution summary

**21 passed in 0.81 seconds** using workspace-local Python 3.12.16. Command: `uv run --cache-dir .uv-cache --python .python/cpython-3.12.16-windows-x86_64-none/python.exe --with-requirements requirements.txt -- python -m pytest -q`. The full model training/evaluation workflow completed on the verified 284,807-row dataset.

| ID | Test description | Input | Expected output | Actual output | Status |
|---|---|---|---|---|---|
| UT-01 | Model loading and repeatable inference | Test artifact; same row twice | Loaded model; stable anomaly score | Matched; stable | PASS |
| UT-02 | Threshold tier boundaries | Scores below/at configured cutoffs | NORMAL/SUSPICIOUS/HIGH RISK | All three tiers matched | PASS |
| UT-03 | Invalid values | Negative amount, NaN, text | Reject each transaction | All rejected | PASS |
| UT-04 | Missing/extra features | Incomplete row and unexpected Class | Descriptive validation errors | Both rejected | PASS |
| UT-05 | Batch inference/history | Two valid rows | Two results and history entries | Two returned and recorded | PASS |
| UT-06 | Batch validation atomicity | Valid then malformed row | Reject with history unchanged | Matched | PASS |
| UT-07 | Duplicate ID behavior | Identical retry then changed values | Idempotent retry; conflicting reuse rejected | Matched; one history row | PASS |
| UT-08 | Simulator | Three generated rows and fixed seed | Model-scored simulated records | All marked simulated | PASS |
| UT-09 | Missing model artifact | Nonexistent artifact | Actionable error | Correct error | PASS |
| IT-01 | Health and dashboard | Flask test client | Ready JSON and HTML | HTTP 200 | PASS |
| IT-02 | Single transaction API | Complete feature JSON | Structured model response/history | HTTP 200 | PASS |
| IT-03 | Batch API | Two valid transactions | Two prediction results | HTTP 200; two results | PASS |
| IT-04 | Invalid API input | Wrong shape/incomplete row | JSON validation errors | HTTP 400 | PASS |
| IT-05 | Simulation API | Five rows and fixed seed | Scored results marked simulated | HTTP 200; all marked | PASS |
| IT-06 | Metrics API without model | Missing artifact | HTTP 503 | HTTP 503 | PASS |
| IT-07 | Missing-model health response | Missing model artifact | HTTP 503 without filesystem path | Generic model-unavailable response | PASS |
| IT-08 | Invalid simulation body | JSON array | HTTP 400 JSON error | HTTP 400 | PASS |
| IT-09 | Request size cap | Body larger than 2 MiB | HTTP 413 JSON error | HTTP 413 | PASS |

## Dataset-backed evaluation

Baseline: precision 0.2804, recall 0.3061, F1 0.2927, PR-AUC 0.1717, ROC-AUC 0.9539; TP 30, FP 77, FN 68, TN 56,787.

Tuned: precision 0.2162, recall 0.3265, F1 0.2602, PR-AUC 0.1553, ROC-AUC 0.9550; TP 32, FP 116, FN 66, TN 56,748.

## Live integration smoke check

With `py app.py` running, verified `/api/health`, `/api/config`, `/api/metrics`, `/api/predict`, duplicate retry, `/api/predict/batch`, `/api/simulate`, `/api/transactions`, `/api/alerts`, and `/`. Health reported IsolationForest, metrics returned two model rows, a single inference returned `INLIER` / `NORMAL` with score `-0.144698`, batch returned two results, and five seeded simulations were all marked simulated. A 100-row seeded simulation produced 86 NORMAL, 8 SUSPICIOUS, and 6 HIGH RISK model outputs (the simulator intentionally oversamples model-scored anomalies; this is not natural prevalence). The Chrome dashboard rendered held-out metrics and processed ten simulator rows; the latest scored HIGH RISK at 0.188046. Anomaly flags are not confirmed fraud labels.

## Deployment smoke check

Loaded the tracked `fraud_detector.joblib` and exercised the dashboard, health, config, metrics, single prediction, two-row batch, three-row simulation, transactions, and alerts through Flask's test client. All nine routes returned HTTP 200; the real artifact reported IsolationForest, both model metric rows loaded, and simulated rows were marked as simulated. Render's external deployment was not run because no Render account/service is connected to this workspace.
