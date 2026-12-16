"""Reproducible training, held-out evaluation, and report generation.

Run from any directory with ``py src/train_model.py`` from the repository root.
The untouched test set is used only after the tuned threshold has been fixed on
the training validation split.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DATA = ROOT / "data" / "creditcard.csv"
MODEL_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RANDOM_STATE = int(CONFIG["random_state"])


def evaluate(name, model, x, y, threshold):
    scores = -model.decision_function(x)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Model": name, "Threshold": float(threshold),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1_Score": f1_score(y, pred, zero_division=0),
        "PR_AUC": average_precision_score(y, scores),
        "ROC_AUC": roc_auc_score(y, scores),
        "True_Positives": int(tp), "False_Positives": int(fp),
        "False_Negatives": int(fn), "True_Negatives": int(tn),
        "False_Positive_Rate": fp / (fp + tn) if fp + tn else 0.0,
        "False_Negative_Rate": fn / (fn + tp) if fn + tp else 0.0,
        "_scores": scores, "_pred": pred}


def save_figures(df, y_test, results):
    FIGURES.mkdir(parents=True, exist_ok=True)
    labels = ["Genuine", "Fraud"]
    for key, title, filename in [("Baseline Isolation Forest", "Baseline confusion matrix", "baseline_confusion_matrix.png"),
                                  ("Tuned Isolation Forest", "Tuned confusion matrix", "tuned_confusion_matrix.png")]:
        r = next(z for z in results if z["Model"] == key)
        cm = confusion_matrix(y_test, r["_pred"], labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4)); ax.imshow(cm, cmap="Blues")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
               xlabel="Predicted", ylabel="Actual", title=title)
        for (i, j), value in np.ndenumerate(cm): ax.text(j, i, str(value), ha="center", va="center")
        fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in results:
        p, rec, _ = precision_recall_curve(y_test, r["_scores"])
        ax.plot(rec, p, label=f'{r["Model"]} (AP={r["PR_AUC"]:.3f})')
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–Recall curve"); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES / "precision_recall_curve.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["_scores"]); ax.plot(fpr, tpr, label=f'{r["Model"]} (AUC={r["ROC_AUC"]:.3f})')
    ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve"); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES / "roc_curve.png", dpi=150); plt.close(fig)
    names = [r["Model"].replace(" Isolation Forest", "") for r in results]
    fig, ax = plt.subplots(figsize=(8, 4)); width = .18; metrics = ["Precision", "Recall", "F1_Score", "PR_AUC", "ROC_AUC"]
    for i, metric in enumerate(metrics): ax.bar(np.arange(len(results)) + (i-2)*width, [r[metric] for r in results], width, label=metric)
    ax.set(xticks=np.arange(len(results)), xticklabels=names, ylim=(0, 1), title="Held-out model comparison"); ax.legend(ncol=3); fig.tight_layout()
    fig.savefig(FIGURES / "model_performance_comparison.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4)); df["Class"].value_counts().reindex([0, 1], fill_value=0).plot.bar(ax=ax, color=["#4c78a8", "#e45756"])
    ax.set(xticklabels=["Genuine", "Fraud"], ylabel="Transactions", title="Observed dataset class distribution"); fig.tight_layout(); fig.savefig(FIGURES / "class_distribution.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.hist(df["Amount"], bins=60, color="#4c78a8"); ax.set(xlabel="Amount", ylabel="Transactions", title="Transaction amount distribution"); fig.tight_layout(); fig.savefig(FIGURES / "amount_distribution.png", dpi=150); plt.close(fig)
    tuned = next(r for r in results if r["Model"] == "Tuned Isolation Forest")
    fig, ax = plt.subplots(figsize=(6, 4));
    for cls, name in [(0, "Genuine"), (1, "Fraud")]: ax.hist(tuned["_scores"][np.asarray(y_test) == cls], bins=50, alpha=.65, label=name)
    ax.axvline(tuned["Threshold"], color="black", linestyle="--", label="Decision threshold"); ax.set(xlabel="Anomaly score (higher = more unusual)", ylabel="Transactions", title="Tuned model anomaly score distribution"); ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "anomaly_score_distribution.png", dpi=150); plt.close(fig)


def write_reports(df, y_test, results, threshold, high_threshold):
    public = [{k: v for k, v in row.items() if not k.startswith("_")} for row in results]
    pd.DataFrame(public).to_csv(REPORTS / "model_comparison.csv", index=False)
    columns = list(public[0])
    table = "| " + " | ".join(columns) + " |\n| " + " | ".join(["---"] * len(columns)) + " |\n"
    table += "\n".join("| " + " | ".join(f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in columns) + " |" for row in public)
    baseline, tuned = results
    evaluation = f"""# Performance evaluation

Generated by `py src/train_model.py` from the supplied local dataset. The test partition is stratified and held out from training and threshold selection. Results below are experimental metrics, not calibrated probabilities.

{table}

![Baseline confusion matrix](figures/baseline_confusion_matrix.png)
![Tuned confusion matrix](figures/tuned_confusion_matrix.png)
![Precision–Recall curve](figures/precision_recall_curve.png)
![ROC curve](figures/roc_curve.png)
![Performance comparison](figures/model_performance_comparison.png)
![Class distribution](figures/class_distribution.png)
![Amount distribution](figures/amount_distribution.png)
![Anomaly score distribution](figures/anomaly_score_distribution.png)

Accuracy is not a useful stand-alone objective for this dataset: a classifier that predicts every row as genuine already exceeds 99.8% accuracy while detecting no fraud. Precision, recall, F1, PR-AUC, false-positive rate, and false-negative rate expose the operational trade-off. PR-AUC is especially informative with a rare positive class.

The tuned threshold ({threshold:.8g}) maximizes validation F1. The high-risk alert threshold ({high_threshold:.8g}) is the greater of the 99th percentile of validation genuine scores and the configured score gap above the tuned threshold; it is a severity tier, not a probability. Baseline predictions use the fitted estimator's native decision boundary.
"""
    (REPORTS / "performance_evaluation.md").write_text(evaluation, encoding="utf-8")
    (REPORTS / "result_analysis.md").write_text(f"""# Result analysis

## Data and imbalance

The local Kaggle credit card dataset has {len(df):,} rows and {len(df.columns)-1} numeric inputs (Time, Amount, V1–V28) plus Class. Genuine: {(df.Class==0).sum():,}; fraud-labelled: {(df.Class==1).sum():,} ({df.Class.mean()*100:.4f}%). These are dataset labels used for offline evaluation; a live model output is only an anomaly signal.

## Preprocessing and method

An 80/20 stratified train/test split uses random state 42. The baseline scaler is fitted on its training partition. The tuned threshold uses a further stratified training/validation split; its scaler is fitted on subtraining rows only, then reused for validation, test, and serving. Isolation Forest isolates unusual observations through random feature and split selection; shorter average isolation paths receive more anomalous scores. It detects unusualness rather than confirming criminal fraud.

## Results

{table}

The baseline uses the estimator's native boundary. The tuned model is fitted on a training subpartition; its score threshold is selected by maximum F1 on a separate validation partition and applied once to the untouched test partition. See [performance evaluation](performance_evaluation.md) for charts and confusion matrices.

Baseline confusion counts: TP={baseline['True_Positives']}, FP={baseline['False_Positives']}, FN={baseline['False_Negatives']}, TN={baseline['True_Negatives']}. Tuned counts: TP={tuned['True_Positives']}, FP={tuned['False_Positives']}, FN={tuned['False_Negatives']}, TN={tuned['True_Negatives']}. False positives are genuine records escalated for review; false negatives are fraud-labelled records missed by the detector. Lowering the threshold generally increases detection and false alarms.

Scores are relative anomaly scores, not calibrated fraud probabilities. Isolation Forest has no native feature importance; no causal or feature-importance claim is made here. Limitations include anonymized features, one static dataset, no temporal/customer graph context, dataset shift, and threshold sensitivity. Future work: time-aware validation, supervised comparator models on the same split, calibration only if justified, drift monitoring, reviewer feedback, and latency/load assessment.

![Class distribution](figures/class_distribution.png)
![Anomaly score distribution](figures/anomaly_score_distribution.png)
""", encoding="utf-8")


def main():
    if not DATA.is_file():
        raise SystemExit(f"Dataset missing: {DATA}\nDownload Kaggle creditcard.csv and place it at data/creditcard.csv")
    df = pd.read_csv(DATA)
    if "Class" not in df or df["Class"].isna().any(): raise ValueError("Dataset must include a complete Class target column")
    features = [c for c in df.columns if c != "Class"]
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in features): raise ValueError("All model input columns must be numeric")
    x, y = df[features], df["Class"].astype(int)
    if x.isna().any().any() or not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Feature columns contain missing or non-finite values; clean the source data first")
    if set(y.unique()) != {0, 1}: raise ValueError("Class must contain both labels 0 and 1")
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(x, y, test_size=float(CONFIG["test_size"]), stratify=y, random_state=RANDOM_STATE)
    x_sub_raw, x_val_raw, y_sub, y_val = train_test_split(x_train_raw, y_train, test_size=float(CONFIG["validation_size"]), stratify=y_train, random_state=RANDOM_STATE)
    baseline_scaler = StandardScaler().fit(x_train_raw)
    baseline_train = baseline_scaler.transform(x_train_raw)
    baseline_test = baseline_scaler.transform(x_test_raw)
    # The tuned scaler is fitted only on subtraining rows; validation is not
    # allowed to influence either preprocessing or threshold selection.
    scaler = StandardScaler().fit(x_sub_raw)
    x_sub = scaler.transform(x_sub_raw)
    x_val = scaler.transform(x_val_raw)
    x_test = scaler.transform(x_test_raw)
    baseline = IsolationForest(n_estimators=int(CONFIG["n_estimators"]), contamination=float(y_train.mean()), random_state=RANDOM_STATE, n_jobs=-1).fit(baseline_train)
    tuned = IsolationForest(n_estimators=int(CONFIG["n_estimators"]), contamination="auto", random_state=RANDOM_STATE, n_jobs=-1).fit(x_sub)
    val_scores = -tuned.decision_function(x_val)
    p, r, thresholds = precision_recall_curve(y_val, val_scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    threshold = float(thresholds[int(np.argmax(f1))])
    genuine_scores = val_scores[np.asarray(y_val) == 0]
    high_threshold = float(max(threshold + float(CONFIG["high_risk_score_gap"]),
        np.quantile(genuine_scores, float(CONFIG["high_risk_genuine_quantile"]))))
    # decision_function is score_samples - offset_; sklearn's native label
    # flips at decision_function == 0, so the negated score threshold is 0.
    results = [evaluate("Baseline Isolation Forest", baseline, baseline_test, y_test, 0.0),
               evaluate("Tuned Isolation Forest", tuned, x_test, y_test, threshold)]
    MODEL_DIR.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    simulation = {name: {"mean": float(x_sub_raw[name].mean()), "std": float(x_sub_raw[name].std(ddof=0)),
                         "min": float(x_sub_raw[name].min()), "max": float(x_sub_raw[name].max())} for name in features}
    # Store a small unlabeled reservoir of empirical normal-like rows and rows
    # that this fitted detector scores above its threshold. Labels are not used
    # to choose examples; the live simulator still predicts each jittered row.
    sub_scores = -tuned.decision_function(x_sub)
    normal_idx = np.flatnonzero(sub_scores < threshold)
    anomaly_idx = np.flatnonzero(sub_scores >= threshold)
    sim_rng = np.random.default_rng(RANDOM_STATE)
    normal_idx = sim_rng.choice(normal_idx, min(int(CONFIG["simulation_normal_pool_size"]), len(normal_idx)), replace=False)
    anomaly_idx = anomaly_idx[np.argsort(sub_scores[anomaly_idx])[-int(CONFIG["simulation_anomaly_pool_size"]):]]
    simulation_samples = {
        "normal": x_sub_raw.iloc[normal_idx].to_dict(orient="records"),
        "high_anomaly": x_sub_raw.iloc[anomaly_idx].to_dict(orient="records"),
    }
    metadata = {"algorithm": "IsolationForest", "random_state": RANDOM_STATE, "n_estimators": int(CONFIG["n_estimators"]),
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "threshold_method": "maximum validation F1", "high_risk_method": "greater of configured score gap above tuned threshold or 99th percentile of validation genuine anomaly scores",
        "high_risk_threshold": high_threshold, "training_rows": len(y_train), "test_rows": len(y_test),
        "configuration": CONFIG,
        "dataset_rows": len(df), "dataset_fraud_rate": float(y.mean()), "feature_count": len(features)}
    joblib.dump({"model": tuned, "scaler": scaler, "features": features, "threshold": threshold,
                 "metadata": metadata, "simulation": simulation,
                 "simulation_samples": simulation_samples}, MODEL_DIR / "fraud_detector.joblib")
    joblib.dump(baseline, MODEL_DIR / "isolation_forest.pkl")
    joblib.dump({"model": baseline, "scaler": baseline_scaler, "features": features}, MODEL_DIR / "isolation_forest_baseline.joblib")
    joblib.dump({"model": tuned, "threshold": threshold}, MODEL_DIR / "isolation_forest_tuned.pkl")
    save_figures(df, y_test, results)
    curves = {}
    for result in results:
        precision, recall, _ = precision_recall_curve(y_test, result["_scores"])
        curves[result["Model"]] = {"precision": precision.tolist(), "recall": recall.tolist()}
    curves["class_distribution"] = {"genuine": int((y == 0).sum()), "fraud": int((y == 1).sum())}
    scores = results[1]["_scores"]
    genuine_scores = scores[np.asarray(y_test) == 0]
    fraud_scores = scores[np.asarray(y_test) == 1]
    edges = np.histogram_bin_edges(scores, bins=40)
    curves["anomaly_distribution"] = {"edges": edges.tolist(),
        "genuine": np.histogram(genuine_scores, bins=edges)[0].tolist(),
        "fraud": np.histogram(fraud_scores, bins=edges)[0].tolist()}
    (REPORTS / "curves.json").write_text(json.dumps(curves), encoding="utf-8")
    write_reports(df, y_test, results, threshold, high_threshold)
    print(pd.DataFrame([{k:v for k,v in row.items() if not k.startswith('_')} for row in results]).to_string(index=False))
    print("Saved serving artifact, model_comparison.csv, reports, and figures.")


if __name__ == "__main__": main()
