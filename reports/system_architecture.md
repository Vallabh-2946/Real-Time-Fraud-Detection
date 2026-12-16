# System architecture

```mermaid
flowchart TD
  UI[HTML / JavaScript dashboard] -->|REST JSON| API[Flask API]
  API --> VALID[Feature and finite-value validation]
  VALID --> SCALE[Persisted StandardScaler]
  SCALE --> IF[Persisted tuned Isolation Forest]
  IF --> SCORE[Negative decision_function anomaly score]
  SCORE --> THRESH[Validation threshold and severity tier]
  THRESH --> HIST[In-memory history and alerts]
  HIST --> API
  API --> UI
  DATA[Local Kaggle CSV] --> TRAIN[Reproducible training and held-out evaluation]
  TRAIN --> ART[Model + scaler + feature order + threshold + metadata]
  TRAIN --> REPORT[Metrics CSV, reports and figures]
  ART --> API
  REPORT --> API
```

`POST /api/predict`, `/api/predict/batch`, and `/api/simulate` share `src/service.py` validation, preprocessing, scoring, threshold classification, and history handling. The artifact is required; missing/corrupt artifacts return an error and never trigger fallback training. Simulation samples bounded feature marginals measured from local training data, marks rows simulated, and uses the same model path.

The metrics endpoint reads the generated held-out comparison CSV and curve data. Dashboard charts and counts are fetched from backend results; no prediction or evaluation metric is fabricated in the browser. History is process-local and resets on restart. See README for commands and API schema.
