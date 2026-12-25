#!/usr/bin/env python3
"""
LogZero Model Verification Script (All 6 Models).

Verifies every model artifact exists, loads cleanly, executes live inference
on sample inputs, and checks SQLite model_training_results history.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import joblib
import numpy as np
import torch
import xgboost as xgb

from app.core.config import (
    AUTOENCODER_META_PATH,
    AUTOENCODER_MODEL_PATH,
    BILSTM_GRU_META_PATH,
    BILSTM_GRU_MODEL_PATH,
    DATABASE_PATH,
    EVALUATION_REPORT_JSON,
    GNN_META_PATH,
    GNN_MODEL_PATH,
    ISOLATION_FOREST_PATH,
    SEQUENCE_LENGTH,
    TRANSFORMER_META_PATH,
    TRANSFORMER_MODEL_PATH,
    XGBOOST_MODEL_PATH,
)
from app.db.crud import get_latest_training_results
from app.db.database import SessionLocal, init_db
from ml_models.deep_models import (
    AttackCorrelationGAT,
    BiLSTMGRUClassifier,
    CompactTransformerClassifier,
    EventAutoencoder,
    GNN_NODE_FEAT_DIM,
    get_device,
)
from ml_models.feature_engineering import CLASS_LABELS, extract_features, features_dict_to_vector


def main():
    device = get_device(prefer_mps=False)  # Deterministic CPU smoke test
    print("=" * 68)
    print("  LogZero 6-Model Verification Report")
    print("=" * 68)

    benign_vec = np.array([features_dict_to_vector(extract_features({
        "event_category": "application", "event_type": "PROCESS_STARTED",
        "application_name": "Notes", "description": "Application Notes started normally",
        "cpu_percent": 3.5, "memory_percent": 4.0,
    }))], dtype=np.float32)
    threat_vec = np.array([features_dict_to_vector(extract_features({
        "event_category": "authentication", "event_type": "FAILED_LOGIN",
        "username": "root", "auth_status": "FAILED", "failure_count_window": 18,
        "src_ip": "185.220.101.5", "dst_port": 22, "is_privileged": True,
        "description": "Multiple failed password attempts for invalid user root (brute force)",
        "cpu_percent": 40.0, "memory_percent": 30.0,
    }))], dtype=np.float32)

    statuses = {}

    # 1. Isolation Forest
    print("\n[1/6] Isolation Forest")
    if not ISOLATION_FOREST_PATH.exists():
        statuses["Isolation Forest"] = "NOT TRAINED"
        print("  Status: NOT TRAINED")
    else:
        try:
            art = joblib.load(ISOLATION_FOREST_PATH)
            b_p = "Anomaly" if art["model"].predict(art["scaler"].transform(benign_vec))[0] == -1 else "Normal"
            t_p = "Anomaly" if art["model"].predict(art["scaler"].transform(threat_vec))[0] == -1 else "Normal"
            print(f"  File: OK ({ISOLATION_FOREST_PATH.stat().st_size:,} bytes) | Benign={b_p} | Threat={t_p}")
            statuses["Isolation Forest"] = "TRAINED"
        except Exception as exc:
            print(f"  Status: ERROR ({exc})")
            statuses["Isolation Forest"] = "ERROR"

    # 2. XGBoost
    print("\n[2/6] XGBoost Classifier")
    if not XGBOOST_MODEL_PATH.exists():
        statuses["XGBoost Classifier"] = "NOT TRAINED"
        print("  Status: NOT TRAINED")
    else:
        try:
            m = xgb.XGBClassifier()
            m.load_model(str(XGBOOST_MODEL_PATH))
            bp = m.predict_proba(benign_vec)[0]
            tp = m.predict_proba(threat_vec)[0]
            print(f"  File: OK ({XGBOOST_MODEL_PATH.stat().st_size:,} bytes) | Benign={CLASS_LABELS[int(np.argmax(bp))]} | Threat={CLASS_LABELS[int(np.argmax(tp))]}")
            statuses["XGBoost Classifier"] = "TRAINED"
        except Exception as exc:
            print(f"  Status: ERROR ({exc})")
            statuses["XGBoost Classifier"] = "ERROR"

    # 3. Autoencoder
    print("\n[3/6] Autoencoder (PyTorch)")
    if not (AUTOENCODER_MODEL_PATH.exists() and AUTOENCODER_META_PATH.exists()):
        statuses["Autoencoder"] = "NOT TRAINED"
        print("  Status: NOT TRAINED")
    else:
        try:
            meta = json.loads(AUTOENCODER_META_PATH.read_text())
            ae = EventAutoencoder(input_dim=16).to(device)
            ae.load_state_dict(torch.load(str(AUTOENCODER_MODEL_PATH), map_location=device))
            ae.eval()
            mean = np.array(meta["scaler_mean"], dtype=np.float32)
            scale = np.array(meta["scaler_scale"], dtype=np.float32)
            with torch.no_grad():
                b_err = float(ae.reconstruction_errors(torch.from_numpy((benign_vec - mean) / scale)).item())
                t_err = float(ae.reconstruction_errors(torch.from_numpy((threat_vec - mean) / scale)).item())
            thr = float(meta["threshold"])
            print(f"  File: OK ({AUTOENCODER_MODEL_PATH.stat().st_size:,} bytes) | thr={thr:.4f} | Benign err={b_err:.4f} | Threat err={t_err:.4f}")
            statuses["Autoencoder"] = "TRAINED"
        except Exception as exc:
            print(f"  Status: ERROR ({exc})")
            statuses["Autoencoder"] = "ERROR"

    # 4. BiLSTM-GRU
    print("\n[4/6] BiLSTM-GRU Sequence Model")
    if not (BILSTM_GRU_MODEL_PATH.exists() and BILSTM_GRU_META_PATH.exists()):
        statuses["BiLSTM-GRU"] = "NOT TRAINED"
        print("  Status: NOT TRAINED")
    else:
        try:
            meta = json.loads(BILSTM_GRU_META_PATH.read_text())
            seq_m = BiLSTMGRUClassifier(input_dim=16, hidden_dim=64, num_classes=3).to(device)
            seq_m.load_state_dict(torch.load(str(BILSTM_GRU_MODEL_PATH), map_location=device))
            seq_m.eval()
            mean = np.array(meta["scaler_mean"], dtype=np.float32)
            scale = np.array(meta["scaler_scale"], dtype=np.float32)
            sample = np.zeros((1, SEQUENCE_LENGTH, 16), dtype=np.float32)
            sample[0, :3, :] = (np.repeat(threat_vec, 3, axis=0) - mean) / scale
            with torch.no_grad():
                probs = torch.softmax(seq_m(torch.from_numpy(sample), lengths=torch.tensor([3])), dim=-1)[0].numpy()
            print(f"  File: OK ({BILSTM_GRU_MODEL_PATH.stat().st_size:,} bytes) | Threat pred={CLASS_LABELS[int(np.argmax(probs))]} probs={[round(float(p), 3) for p in probs]}")
            statuses["BiLSTM-GRU"] = "TRAINED"
        except Exception as exc:
            print(f"  Status: ERROR ({exc})")
            statuses["BiLSTM-GRU"] = "ERROR"

    # 5. Transformer
    print("\n[5/6] Transformer Encoder")
    if not (TRANSFORMER_MODEL_PATH.exists() and TRANSFORMER_META_PATH.exists()):
        statuses["Transformer"] = "NOT TRAINED"
        print("  Status: NOT TRAINED")
    else:
        try:
            meta = json.loads(TRANSFORMER_META_PATH.read_text())
            trf = CompactTransformerClassifier(input_dim=16, d_model=64, nhead=4, num_layers=2, num_classes=3).to(device)
            trf.load_state_dict(torch.load(str(TRANSFORMER_MODEL_PATH), map_location=device))
            trf.eval()
            mean = np.array(meta["scaler_mean"], dtype=np.float32)
            scale = np.array(meta["scaler_scale"], dtype=np.float32)
            sample = np.zeros((1, SEQUENCE_LENGTH, 16), dtype=np.float32)
            mask = np.zeros((1, SEQUENCE_LENGTH), dtype=bool)
            sample[0, :3, :] = (np.repeat(threat_vec, 3, axis=0) - mean) / scale
            mask[0, :3] = True
            with torch.no_grad():
                probs = torch.softmax(trf(torch.from_numpy(sample), mask=torch.from_numpy(mask)), dim=-1)[0].numpy()
            print(f"  File: OK ({TRANSFORMER_MODEL_PATH.stat().st_size:,} bytes) | Threat pred={CLASS_LABELS[int(np.argmax(probs))]} probs={[round(float(p), 3) for p in probs]}")
            statuses["Transformer"] = "TRAINED"
        except Exception as exc:
            print(f"  Status: ERROR ({exc})")
            statuses["Transformer"] = "ERROR"

    # 6. GNN (GAT)
    print("\n[6/6] GNN (2-Layer GAT, Pure PyTorch)")
    if not (GNN_MODEL_PATH.exists() and GNN_META_PATH.exists()):
        statuses["GNN (GAT)"] = "NOT TRAINED"
        print("  Status: NOT TRAINED")
    else:
        try:
            meta = json.loads(GNN_META_PATH.read_text())
            gnn = AttackCorrelationGAT(node_feat_dim=GNN_NODE_FEAT_DIM, hidden_dim=16, n_heads=4).to(device)
            gnn.load_state_dict(torch.load(str(GNN_MODEL_PATH), map_location=device))
            gnn.eval()
            nf = torch.zeros((3, GNN_NODE_FEAT_DIM), dtype=torch.float32)
            nf[0, 3] = 1.0; nf[1, 0] = 1.0; nf[2, 2] = 1.0
            adj = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=torch.float32)
            ei = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
            with torch.no_grad():
                probs = torch.softmax(gnn(nf, adj, ei), dim=-1)[:, 1].numpy()
            print(f"  File: OK ({GNN_MODEL_PATH.stat().st_size:,} bytes) | Sample edge probs={[round(float(p), 3) for p in probs]}")
            statuses["GNN (GAT)"] = "TRAINED"
        except Exception as exc:
            print(f"  Status: ERROR ({exc})")
            statuses["GNN (GAT)"] = "ERROR"

    print("\n[CHECK] Evaluation Report & SQLite History")
    rep_ok = EVALUATION_REPORT_JSON.exists()
    print(f"  Report file: {'OK' if rep_ok else 'MISSING'} ({EVALUATION_REPORT_JSON})")
    init_db()
    db = SessionLocal()
    latest = get_latest_training_results(db)
    db.close()
    print(f"  DB ({DATABASE_PATH}): {len(latest)} distinct model rows recorded")
    for r in latest:
        print(f"    - {r['model_name']} v{r['model_version']}: status={r['status']} acc={r.get('accuracy')} f1={r.get('f1_score')}")

    all_trained = all(v == "TRAINED" for v in statuses.values()) and rep_ok and len(latest) >= 6
    print("\n" + "=" * 68)
    print(f"  OVERALL: {'ALL 6 MODELS VERIFIED & READY' if all_trained else 'INCOMPLETE'}")
    for k, v in statuses.items():
        print(f"    {k:22s}: {v}")
    print("=" * 68)
    return 0 if all_trained else 1


if __name__ == "__main__":
    raise SystemExit(main())
