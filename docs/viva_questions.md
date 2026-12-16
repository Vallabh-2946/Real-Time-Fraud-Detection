# Review 3 viva questions and answers

1. **What problem does the project address?** It ranks transaction records by unusualness so potential cases can be reviewed under highly imbalanced labels.
2. **Why Isolation Forest?** Random partitions tend to isolate unusual points with fewer splits; average path length gives an anomaly signal without requiring labeled fraud during model fitting.
3. **Does an anomaly mean fraud?** No. It means unusual relative to model training data. It may be legitimate and needs further evidence or review.
4. **What is the score?** The service returns the negative scikit-learn `decision_function`; higher values are more anomalous. It is not a calibrated probability.
5. **How is preprocessing kept consistent?** Training fits a StandardScaler once on the training partition and persists that scaler alongside ordered feature names; inference calls the same saved scaler in the same order.
6. **How is the threshold selected?** The tuned experiment chooses the threshold maximizing F1 on a training-only validation partition and evaluates it on an untouched test partition.
7. **Why not report only accuracy?** The genuine class dominates. Predicting every row as genuine can look highly accurate while detecting no fraud. Precision, recall, PR-AUC and the confusion matrix show useful alert performance.
8. **What is a false positive here?** A genuine-labeled record marked anomalous, creating a review cost.
9. **What is a false negative?** A fraud-labeled record not flagged, a missed case.
10. **Why does tuning change precision and recall?** Lowering the anomaly threshold labels more records anomalous, typically increasing recall and the false-alarm count.
11. **How does the simulator work?** It adds small noise to empirical training feature vectors and marks them simulated. It intentionally oversamples rows the fitted model scored as anomalous so the demo can show its alert path. It does not use class labels to force predictions; the actual Isolation Forest scores every row. The oversampling is not the dataset's natural fraud rate.
12. **Does the app connect to a bank?** No. It is a local educational demonstration with no payment gateway or banking integration.
13. **How are repeat transaction IDs handled?** Repeating the same ID and same feature values returns the prior response without duplicating history; reusing that ID with changed values is rejected.
14. **What limitations remain?** Anonymized static data, no customer/device/merchant context, threshold sensitivity, no durable history, and no production load/security assessment.
15. **What would you do next?** Add temporal and entity context, time-aware evaluation, cost-sensitive alert tuning, drift monitoring, feedback labels, persistent storage, authentication, and load testing.
