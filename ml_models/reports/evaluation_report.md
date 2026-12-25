# LogZero Model Evaluation Report (6 Models)

- **Generated At:** 2026-12-22T00:30:52.226936+00:00
- **Compute Device:** `cpu`
- **Synthetic Dataset:** Yes (`logzero_synthetic_dataset.csv` + synthetic sequences & campaign graphs)

> **Honesty Disclaimer:** Controlled synthetic dataset generated from simulated benign, suspicious, and dangerous endpoint scenarios. Evaluation metrics reflect separation on this local dataset and do NOT represent real-world cybersecurity performance.

## Model Comparison

| Model | Status | Train Samples | Test Samples | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | TRAINED | 2880 | 720 | 0.9375 | 0.9685 | 0.8693 | 0.9162 | 0.9793 | 0.338 |
| XGBoost Classifier | TRAINED | 2880 | 720 | 0.9722 | 0.9721 | 0.9722 | 0.9721 | 0.9813 | 0.878 |
| Autoencoder | TRAINED | 1484 | 720 | 0.9486 | 0.9046 | 0.9717 | 0.9370 | 0.9865 | 1.219 |
| BiLSTM-GRU | TRAINED | 1440 | 360 | 0.9694 | 0.9694 | 0.9694 | 0.9694 | 0.9837 | 8.439 |
| Transformer | TRAINED | 1440 | 360 | 0.9694 | 0.9694 | 0.9694 | 0.9694 | 0.9829 | 14.858 |
| GNN (GAT) | TRAINED | 208 | 52 | 0.9820 | 0.9714 | 0.9605 | 0.9659 | 0.9789 | 11.058 |
