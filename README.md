# LogZero — 6-Model AI Endpoint Security & SOC Platform

LogZero monitors real macOS/Linux/Windows laptop events (`psutil`), scores them with **6 genuinely trained machine learning & deep learning models** using **dynamic fast/deep path switching (<200 ms)**, stores everything permanently in **SQLite (`database/logzero.db`)**, and streams live detections to a **React + Recharts** dashboard via **WebSockets**.

## Active Models (All 6 Trained & Verified)

| # | Model | Tier | Artifact | Purpose |
|---|---|---|---|---|
| 1 | **Isolation Forest** (Scikit-learn) | `FAST` | `ml_models/saved_models/isolation_forest.joblib` | Unsupervised anomaly detection |
| 2 | **XGBoost Classifier** | `FAST` | `ml_models/saved_models/xgboost_classifier.json` | Multi-class classification (`BENIGN` / `SUSPICIOUS` / `DANGEROUS`) |
| 3 | **Autoencoder** (PyTorch, `16->32->16->8->16->32->16`) | `FAST` | `ml_models/saved_models/autoencoder.pt` | Benign-only reconstruction anomaly detector (95th-percentile threshold) |
| 4 | **BiLSTM-GRU** (PyTorch) | `DEEP` | `ml_models/saved_models/bilstm_gru.pt` | Sequence model over last `N=10` events per user/host for multi-stage attacks |
| 5 | **Compact Transformer** (PyTorch, 2 layers / 4 heads / d=64) | `DEEP` | `ml_models/saved_models/transformer_encoder.pt` | Sequence encoder trained on the same synthetic sequences for direct comparison |
| 6 | **2-Layer GAT GNN** (Pure PyTorch dense adjacency) | `DEEP` | `ml_models/saved_models/gnn_gat.pt` | Attack campaign correlation across users, hosts, processes & IPs (last 10 min) |

### Dynamic Model Switching & Threat Score Blending
Configured centrally in [`backend/app/core/config.py`](backend/app/core/config.py):
- **Fast Path (every event):** Isolation Forest + XGBoost + Autoencoder.
- **Deep Path (auto-triggered):** Runs BiLSTM-GRU + Transformer + GNN when fast-path score > `FAST_PATH_SCORE_THRESHOLD` (`30.0`, override via `LOGZERO_DEEP_THRESHOLD`) **or** when fast-path models disagree.
- **Blending Weights:** `THREAT_WEIGHTS_FAST` (`xgb=0.45`, `if=0.25`, `ae=0.30`) and `THREAT_WEIGHTS_DEEP` (`xgb=0.26`, `if=0.12`, `ae=0.14`, `bilstm_gru=0.18`, `transformer=0.16`, `gnn=0.14`). Normalized automatically over active models.

> **Honesty Disclaimer:** All models are trained and evaluated on controlled synthetic tabular, sequence, and graph datasets. Metrics in `ml_models/reports/` and **Result Analysis** do **not** represent real-world cybersecurity benchmarks.

## Quick Start (from `/Users/ashishkumar/Desktop/food/logzero`)

### 1. Install Dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
(cd frontend && npm install)
```
*(No `torch_geometric` installation needed — the 2-layer GAT uses pure PyTorch with a dense adjacency matrix.)*

### 2. Train & Verify All 6 Models
```bash
.venv/bin/python train_models.py
.venv/bin/python verify_models.py
```

### 3. Start Backend, Frontend & Agent (3 Terminals)
```bash
# Terminal 1 — FastAPI + SQLite + WebSocket (port 8000)
./run.sh

# Terminal 2 — React Dashboard (port 3000)
cd frontend && npm run dev

# Terminal 3 — Real Laptop Monitoring Agent
.venv/bin/python -u agent/monitor_agent.py
```

### Key API Endpoints
- `GET /api/v1/models/status` — honest `TRAINED` / `NOT TRAINED` / `ERROR` status for all 6 models
- `GET /api/v1/models/training-results` — evaluation metrics & confusion matrices from SQLite
- `POST /api/v1/events/ingest` & `POST /api/v1/analyze` — returns `is_threat`, `confidence`, `threat_type`, `inference_latency_ms`, `parsed_template`, `reconstruction_anomaly`, `gnn_correlation`, `soar_actions`, `explainable_ai`
- `GET /api/v1/campaigns` — GNN correlated campaigns, entities & related alert IDs
- `GET /api/v1/export/{events,predictions,alerts,training-results}` — sanitized CSV exports

### Undo / Restore Baseline
A full git snapshot exists at tag `baseline-before-mods` (commit `38b275a`) plus a backup DB copy at `database/backups/logzero_baseline_20261222.db`.
