# Review 3 demonstration guide

## Before the presentation

1. Install the dependencies using the README Windows commands.
2. In the Review 3 bundle, the trained artifact and metric outputs are already included. For a fresh source clone, place the Kaggle dataset at `data/creditcard.csv` and run `py src/train_model.py` to create them.
3. Run `py -m pytest -q`; report the real test summary.
4. Start `py app.py` and open `http://127.0.0.1:5000`.

## Live walkthrough

1. Explain the rare-fraud problem and why accuracy alone is inadequate.
2. Show the held-out baseline/tuned metrics and generated confusion, PR, ROC, and anomaly-score plots.
3. Explain the validation-selected threshold and that an anomaly score is not a fraud probability.
4. Click **Simulate one** and **Simulate 10**. Explain that empirical vectors are slightly perturbed and model-scored anomaly examples are intentionally oversampled to make the alert flow demonstrable. Each result is marked simulated; this is not the dataset's natural fraud rate.
5. Show dashboard transaction history, risk tiers, and alert panel. The same backend stores each scored record in memory.
6. Open `GET /api/health`, `GET /api/config`, `GET /api/metrics`; optionally use `POST /api/predict` with a complete feature object.
7. State limitations plainly: synthetic independent-feature sampling, volatile history, static anonymized dataset, and no live payment connection.

Never present an anomaly as confirmed fraud. If artifacts are missing, the dashboard reports that clearly; do not claim successful scoring until a locally trained artifact is available.
