# Result analysis

## Data and imbalance

The local Kaggle credit card dataset has 284,807 rows and 30 numeric inputs (Time, Amount, V1–V28) plus Class. Genuine: 284,315; fraud-labelled: 492 (0.1727%). These are dataset labels used for offline evaluation; a live model output is only an anomaly signal.

## Preprocessing and method

An 80/20 stratified train/test split uses random state 42. The baseline scaler is fitted on its training partition. The tuned threshold uses a further stratified training/validation split; its scaler is fitted on subtraining rows only, then reused for validation, test, and serving. Isolation Forest isolates unusual observations through random feature and split selection; shorter average isolation paths receive more anomalous scores. It detects unusualness rather than confirming criminal fraud.

## Results

| Model | Threshold | Precision | Recall | F1_Score | PR_AUC | ROC_AUC | True_Positives | False_Positives | False_Negatives | True_Negatives | False_Positive_Rate | False_Negative_Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Isolation Forest | 0.0000 | 0.2804 | 0.3061 | 0.2927 | 0.1717 | 0.9539 | 30 | 77 | 68 | 56787 | 0.0014 | 0.6939 |
| Tuned Isolation Forest | 0.1321 | 0.2162 | 0.3265 | 0.2602 | 0.1553 | 0.9550 | 32 | 116 | 66 | 56748 | 0.0020 | 0.6735 |

The baseline uses the estimator's native boundary. The tuned model is fitted on a training subpartition; its score threshold is selected by maximum F1 on a separate validation partition and applied once to the untouched test partition. See [performance evaluation](performance_evaluation.md) for charts and confusion matrices.

Baseline confusion counts: TP=30, FP=77, FN=68, TN=56787. Tuned counts: TP=32, FP=116, FN=66, TN=56748. False positives are genuine records escalated for review; false negatives are fraud-labelled records missed by the detector. Lowering the threshold generally increases detection and false alarms.

Scores are relative anomaly scores, not calibrated fraud probabilities. Isolation Forest has no native feature importance; no causal or feature-importance claim is made here. Limitations include anonymized features, one static dataset, no temporal/customer graph context, dataset shift, and threshold sensitivity. Future work: time-aware validation, supervised comparator models on the same split, calibration only if justified, drift monitoring, reviewer feedback, and latency/load assessment.

![Class distribution](figures/class_distribution.png)
![Anomaly score distribution](figures/anomaly_score_distribution.png)
