#!/usr/bin/env python3
"""
LogZero Automated ML Training Pipeline (All 6 Models).

Single command:
    .venv/bin/python train_models.py

Trains & evaluates with fixed random seeds (strict train/val/test separation):
  1. Isolation Forest (Scikit-learn)   -> ml_models/saved_models/isolation_forest.joblib
  2. XGBoost Classifier (XGBoost)      -> ml_models/saved_models/xgboost_classifier.json
  3. Autoencoder (PyTorch, benign-only)-> ml_models/saved_models/autoencoder.pt
  4. BiLSTM-GRU (PyTorch sequence)     -> ml_models/saved_models/bilstm_gru.pt
  5. Transformer Encoder (PyTorch seq) -> ml_models/saved_models/transformer_encoder.pt
  6. 2-Layer GAT GNN (Pure PyTorch)    -> ml_models/saved_models/gnn_gat.pt

Records all evaluation metrics in ml_models/reports/ and SQLite (model_training_results).
"""
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from app.core.config import (
    AUTOENCODER_META_PATH,
    AUTOENCODER_MODEL_PATH,
    BILSTM_GRU_META_PATH,
    BILSTM_GRU_MODEL_PATH,
    DATABASE_PATH,
    DEFAULT_DATASET_PATH,
    EVALUATION_REPORT_JSON,
    EVALUATION_REPORT_MD,
    GNN_META_PATH,
    GNN_MODEL_PATH,
    ISOLATION_FOREST_PATH,
    MODEL_METADATA_PATH,
    SEQUENCE_LENGTH,
    TRANSFORMER_META_PATH,
    TRANSFORMER_MODEL_PATH,
    XGBOOST_MODEL_PATH,
)
from app.db.crud import record_training_result
from app.db.database import SessionLocal, init_db
from ml_models.dataset_generator import (
    DATASET_DISCLAIMER,
    generate_synthetic_dataset,
)
from ml_models.deep_models import (
    AttackCorrelationGAT,
    BiLSTMGRUClassifier,
    CompactTransformerClassifier,
    EventAutoencoder,
    GNN_NODE_FEAT_DIM,
    get_device,
)
from ml_models.feature_engineering import CLASS_LABELS, FEATURE_NAMES
from ml_models.sequence_graph_data import (
    generate_synthetic_graphs,
    generate_synthetic_sequences,
)

MODEL_VERSION = "3.0.0"
SEED = 42


def set_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def load_or_create_dataset(dataset_path: Path):
    if dataset_path.exists():
        print(f"[DATASET] Found existing dataset: {dataset_path}")
        df = pd.read_csv(dataset_path)
        is_synthetic = "synthetic" in dataset_path.name.lower()
    else:
        print(f"[DATASET] Generating controlled synthetic dataset at {dataset_path}...")
        df = generate_synthetic_dataset(dataset_path, seed=SEED, n_samples=3600)
        is_synthetic = True
        print(f"[DATASET] Saved {len(df)} samples")

    missing = [c for c in FEATURE_NAMES + ["label_id"] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df, is_synthetic


def train_isolation_forest(X_train, X_test, y_test, dataset_name, is_synthetic):
    print("\n--- [1/6] Training Isolation Forest ---")
    t0 = time.time()
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    params = {"n_estimators": 200, "contamination": 0.35, "max_samples": "auto", "random_state": SEED}
    model = IsolationForest(**params, n_jobs=-1)
    model.fit(X_train_s)

    train_scores = model.decision_function(X_train_s)
    score_min = float(np.percentile(train_scores, 1))
    score_max = float(np.percentile(train_scores, 99))

    y_bin = (y_test > 0).astype(int)
    y_pred = (model.predict(X_test_s) == -1).astype(int)
    test_scores = model.decision_function(X_test_s)

    acc = float(accuracy_score(y_bin, y_pred))
    prec = float(precision_score(y_bin, y_pred, zero_division=0))
    rec = float(recall_score(y_bin, y_pred, zero_division=0))
    f1 = float(f1_score(y_bin, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_bin, -test_scores))
    except ValueError:
        auc = None
    cm = confusion_matrix(y_bin, y_pred, labels=[0, 1]).tolist()
    dur = round(time.time() - t0, 3)

    joblib.dump({
        "model": model,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES,
        "score_min": score_min,
        "score_max": score_max,
        "model_name": "Isolation Forest",
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }, ISOLATION_FOREST_PATH)
    print(f"[SAVED] {ISOLATION_FOREST_PATH} | acc={acc:.4f} f1={f1:.4f} ({dur}s)")

    return {
        "model_name": "Isolation Forest",
        "model_version": MODEL_VERSION,
        "status": "TRAINED",
        "description": "Scikit-learn Isolation Forest anomaly detector with StandardScaler.",
        "dataset_name": dataset_name,
        "is_synthetic_dataset": is_synthetic,
        "dataset_disclaimer": DATASET_DISCLAIMER,
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "feature_count": len(FEATURE_NAMES),
        "accuracy": round(acc, 4),
        "precision_score": round(prec, 4),
        "recall_score": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm,
        "class_labels": ["NORMAL", "ANOMALY"],
        "per_class_metrics": classification_report(y_bin, y_pred, target_names=["NORMAL", "ANOMALY"], output_dict=True, zero_division=0),
        "hyperparameters": params,
        "model_file_path": str(ISOLATION_FOREST_PATH.relative_to(PROJECT_ROOT)),
        "training_duration_sec": dur,
    }


def train_xgboost(X_train, y_train, X_test, y_test, dataset_name, is_synthetic):
    print("\n--- [2/6] Training XGBoost Classifier ---")
    t0 = time.time()
    params = {
        "n_estimators": 200, "max_depth": 5, "learning_rate": 0.08,
        "subsample": 0.85, "colsample_bytree": 0.85,
        "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
        "random_state": SEED, "n_jobs": -1,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    try:
        auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted"))
    except ValueError:
        auc = None
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist()
    dur = round(time.time() - t0, 3)

    model.save_model(str(XGBOOST_MODEL_PATH))
    print(f"[SAVED] {XGBOOST_MODEL_PATH} | acc={acc:.4f} f1={f1:.4f} ({dur}s)")

    return {
        "model_name": "XGBoost Classifier",
        "model_version": MODEL_VERSION,
        "status": "TRAINED",
        "description": "XGBoost multi-class threat classifier (BENIGN / SUSPICIOUS / DANGEROUS).",
        "dataset_name": dataset_name,
        "is_synthetic_dataset": is_synthetic,
        "dataset_disclaimer": DATASET_DISCLAIMER,
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "feature_count": len(FEATURE_NAMES),
        "accuracy": round(acc, 4),
        "precision_score": round(prec, 4),
        "recall_score": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm,
        "class_labels": CLASS_LABELS,
        "per_class_metrics": classification_report(y_test, y_pred, target_names=CLASS_LABELS, output_dict=True, zero_division=0),
        "hyperparameters": params,
        "model_file_path": str(XGBOOST_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "training_duration_sec": dur,
    }


def train_autoencoder(X_train, y_train, X_test, y_test, device: torch.device, dataset_name: str, is_synthetic: bool):
    print(f"\n--- [3/6] Training Autoencoder (PyTorch on {device}) ---")
    t0 = time.time()
    # Benign rows ONLY for training & threshold calibration (strict split)
    X_benign_all = X_train[y_train == 0]
    X_ben_tr, X_ben_val = train_test_split(X_benign_all, test_size=0.15, random_state=SEED)

    scaler = StandardScaler()
    X_ben_tr_s = scaler.fit_transform(X_ben_tr).astype(np.float32)
    X_ben_val_s = scaler.transform(X_ben_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    model = EventAutoencoder(input_dim=len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    loader = DataLoader(TensorDataset(torch.from_numpy(X_ben_tr_s)), batch_size=64, shuffle=True)
    epochs = 25
    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            recon = model(bx)
            loss = criterion(recon, bx)
            loss.backward()
            optimizer.step()

    # 95th percentile threshold on held-out benign validation split
    model.eval()
    with torch.no_grad():
        val_errs = model.reconstruction_errors(torch.from_numpy(X_ben_val_s).to(device)).cpu().numpy()
        test_errs = model.reconstruction_errors(torch.from_numpy(X_test_s).to(device)).cpu().numpy()

    threshold = float(np.percentile(val_errs, 95))
    err_min = float(np.percentile(val_errs, 5))
    err_p99_risk = float(max(threshold * 4.0, np.percentile(test_errs, 95)))

    y_bin = (y_test > 0).astype(int)
    y_pred = (test_errs > threshold).astype(int)

    acc = float(accuracy_score(y_bin, y_pred))
    prec = float(precision_score(y_bin, y_pred, zero_division=0))
    rec = float(recall_score(y_bin, y_pred, zero_division=0))
    f1 = float(f1_score(y_bin, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_bin, test_errs))
    except ValueError:
        auc = None
    cm = confusion_matrix(y_bin, y_pred, labels=[0, 1]).tolist()
    dur = round(time.time() - t0, 3)

    torch.save(model.to("cpu").state_dict(), str(AUTOENCODER_MODEL_PATH))
    AUTOENCODER_META_PATH.write_text(json.dumps({
        "model_name": "Autoencoder",
        "model_version": MODEL_VERSION,
        "architecture": "16 -> 32 -> 16 -> 8 -> 16 -> 32 -> 16",
        "device_trained": str(device),
        "threshold": threshold,
        "threshold_percentile": 95,
        "err_min": err_min,
        "err_scale_max": err_p99_risk,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "feature_names": FEATURE_NAMES,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"[SAVED] {AUTOENCODER_MODEL_PATH} | thr(p95)={threshold:.5f} | acc={acc:.4f} f1={f1:.4f} ({dur}s)")

    return {
        "model_name": "Autoencoder",
        "model_version": MODEL_VERSION,
        "status": "TRAINED",
        "description": "PyTorch symmetric Autoencoder (16->32->16->8->16->32->16) trained on BENIGN rows only; threshold at benign val 95th percentile.",
        "dataset_name": dataset_name,
        "is_synthetic_dataset": is_synthetic,
        "dataset_disclaimer": DATASET_DISCLAIMER,
        "training_samples": int(len(X_ben_tr)),
        "testing_samples": int(len(X_test)),
        "feature_count": len(FEATURE_NAMES),
        "accuracy": round(acc, 4),
        "precision_score": round(prec, 4),
        "recall_score": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm,
        "class_labels": ["NORMAL", "ANOMALY"],
        "per_class_metrics": classification_report(y_bin, y_pred, target_names=["NORMAL", "ANOMALY"], output_dict=True, zero_division=0),
        "hyperparameters": {"epochs": epochs, "lr": 1e-3, "batch_size": 64, "threshold_p95": round(threshold, 5), "device": str(device)},
        "model_file_path": str(AUTOENCODER_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "training_duration_sec": dur,
    }


def _scale_sequences(X: np.ndarray, masks: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    safe_scale = np.where(scale < 1e-8, 1.0, scale)
    scaled = (X - mean.reshape(1, 1, -1)) / safe_scale.reshape(1, 1, -1)
    scaled = np.where(masks[:, :, None], scaled, 0.0)
    return scaled.astype(np.float32)


def train_sequence_model(
    model_name: str,
    model: nn.Module,
    save_path: Path,
    meta_path: Path,
    X_tr, len_tr, mask_tr, y_tr,
    X_te, len_te, mask_te, y_te,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    device: torch.device,
    use_mask: bool = False,
    epochs: int = 20,
    description: str = "",
):
    t0 = time.time()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    ds = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(len_tr),
        torch.from_numpy(mask_tr),
        torch.from_numpy(y_tr),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, bl, bm, by in loader:
            bx, bl, bm, by = bx.to(device), bl.to(device), bm.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx, mask=bm) if use_mask else model(bx, lengths=bl)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        tx = torch.from_numpy(X_te).to(device)
        tl = torch.from_numpy(len_te).to(device)
        tm = torch.from_numpy(mask_te).to(device)
        logits = model(tx, mask=tm) if use_mask else model(tx, lengths=tl)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        y_pred = np.argmax(probs, axis=-1)

    acc = float(accuracy_score(y_te, y_pred))
    prec = float(precision_score(y_te, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_te, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_te, y_pred, average="weighted", zero_division=0))
    try:
        auc = float(roc_auc_score(y_te, probs, multi_class="ovr", average="weighted"))
    except ValueError:
        auc = None
    cm = confusion_matrix(y_te, y_pred, labels=[0, 1, 2]).tolist()
    dur = round(time.time() - t0, 3)

    torch.save(model.to("cpu").state_dict(), str(save_path))
    meta_path.write_text(json.dumps({
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "seq_len": SEQUENCE_LENGTH,
        "device_trained": str(device),
        "scaler_mean": scaler_mean.tolist(),
        "scaler_scale": scaler_scale.tolist(),
        "class_labels": CLASS_LABELS,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"[SAVED] {save_path} | acc={acc:.4f} f1={f1:.4f} ({dur}s)")

    return {
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "status": "TRAINED",
        "description": description,
        "dataset_name": "synthetic_multistage_sequences",
        "is_synthetic_dataset": True,
        "dataset_disclaimer": DATASET_DISCLAIMER,
        "training_samples": int(len(X_tr)),
        "testing_samples": int(len(X_te)),
        "feature_count": len(FEATURE_NAMES),
        "accuracy": round(acc, 4),
        "precision_score": round(prec, 4),
        "recall_score": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm,
        "class_labels": CLASS_LABELS,
        "per_class_metrics": classification_report(y_te, y_pred, target_names=CLASS_LABELS, output_dict=True, zero_division=0),
        "hyperparameters": {"epochs": epochs, "seq_len": SEQUENCE_LENGTH, "lr": 1.5e-3, "device": str(device)},
        "model_file_path": str(save_path.relative_to(PROJECT_ROOT)),
        "training_duration_sec": dur,
    }


def train_gnn_gat(device: torch.device):
    print(f"\n--- [6/6] Training 2-Layer GAT GNN (Pure PyTorch on {device}) ---")
    t0 = time.time()
    graphs = generate_synthetic_graphs(n_graphs=260, seed=SEED)
    split_idx = int(len(graphs) * 0.8)
    tr_graphs = graphs[:split_idx]
    te_graphs = graphs[split_idx:]

    # Fit feature scaler strictly on event features (cols 4..20) of training graphs
    tr_event_feats = np.concatenate([g["node_features"][:, 4:] for g in tr_graphs], axis=0)
    ev_mean = tr_event_feats.mean(axis=0).astype(np.float32)
    ev_scale = np.where(tr_event_feats.std(axis=0) < 1e-8, 1.0, tr_event_feats.std(axis=0)).astype(np.float32)

    def scale_graph(g):
        nf = g["node_features"].copy()
        nf[:, 4:] = (nf[:, 4:] - ev_mean) / ev_scale
        return nf.astype(np.float32)

    model = AttackCorrelationGAT(node_feat_dim=GNN_NODE_FEAT_DIM, hidden_dim=16, n_heads=4, dropout=0.15).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = 28
    model.train()
    for _ in range(epochs):
        for g in tr_graphs:
            nf = torch.from_numpy(scale_graph(g)).to(device)
            adj = torch.from_numpy(g["adj"]).to(device)
            ei = torch.from_numpy(g["edge_index"]).to(device)
            el = torch.from_numpy(g["edge_labels"]).to(device)
            optimizer.zero_grad()
            logits = model(nf, adj, ei)
            loss = criterion(logits, el)
            loss.backward()
            optimizer.step()

    model.eval()
    all_y = []
    all_pred = []
    all_prob = []
    with torch.no_grad():
        for g in te_graphs:
            nf = torch.from_numpy(scale_graph(g)).to(device)
            adj = torch.from_numpy(g["adj"]).to(device)
            ei = torch.from_numpy(g["edge_index"]).to(device)
            probs = torch.softmax(model(nf, adj, ei), dim=-1)[:, 1].cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            all_y.append(g["edge_labels"])
            all_pred.append(preds)
            all_prob.append(probs)

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = None
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    dur = round(time.time() - t0, 3)

    torch.save(model.to("cpu").state_dict(), str(GNN_MODEL_PATH))
    GNN_META_PATH.write_text(json.dumps({
        "model_name": "GNN (GAT)",
        "model_version": MODEL_VERSION,
        "node_feat_dim": GNN_NODE_FEAT_DIM,
        "backend": "pure_pytorch_dense_gat",
        "device_trained": str(device),
        "event_feat_mean": ev_mean.tolist(),
        "event_feat_scale": ev_scale.tolist(),
        "class_labels": ["NORMAL_EDGE", "CAMPAIGN_EDGE"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"[SAVED] {GNN_MODEL_PATH} | acc={acc:.4f} f1={f1:.4f} ({dur}s)")

    return {
        "model_name": "GNN (GAT)",
        "model_version": MODEL_VERSION,
        "status": "TRAINED",
        "description": "Pure-PyTorch 2-layer Graph Attention Network with dense adjacency for attack campaign correlation.",
        "dataset_name": "synthetic_campaign_graphs",
        "is_synthetic_dataset": True,
        "dataset_disclaimer": DATASET_DISCLAIMER,
        "training_samples": int(len(tr_graphs)),
        "testing_samples": int(len(te_graphs)),
        "feature_count": GNN_NODE_FEAT_DIM,
        "accuracy": round(acc, 4),
        "precision_score": round(prec, 4),
        "recall_score": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm,
        "class_labels": ["NORMAL_EDGE", "CAMPAIGN_EDGE"],
        "per_class_metrics": classification_report(y_true, y_pred, target_names=["NORMAL_EDGE", "CAMPAIGN_EDGE"], output_dict=True, zero_division=0),
        "hyperparameters": {"epochs": epochs, "layers": 2, "heads": 4, "lr": 3e-3, "backend": "pure_pytorch_dense", "device": str(device)},
        "model_file_path": str(GNN_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "training_duration_sec": dur,
    }


def write_reports(results: list, dataset_name: str, is_synthetic: bool, device: torch.device):
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "device_used": str(device),
        "dataset_name": dataset_name,
        "is_synthetic_dataset": is_synthetic,
        "dataset_disclaimer": DATASET_DISCLAIMER,
        "feature_names": FEATURE_NAMES,
        "models": results,
    }
    EVALUATION_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    MODEL_METADATA_PATH.write_text(json.dumps({
        "model_version": MODEL_VERSION,
        "feature_names": FEATURE_NAMES,
        "class_labels": CLASS_LABELS,
        "models_count": len(results),
        "device_used": str(device),
        "trained_at": report["generated_at"],
        "dataset_name": dataset_name,
        "is_synthetic_dataset": is_synthetic,
        "dataset_disclaimer": DATASET_DISCLAIMER,
    }, indent=2), encoding="utf-8")

    lines = [
        "# LogZero Model Evaluation Report (6 Models)",
        "",
        f"- **Generated At:** {report['generated_at']}",
        f"- **Compute Device:** `{device}`",
        f"- **Synthetic Dataset:** Yes (`{dataset_name}` + synthetic sequences & campaign graphs)",
        "",
        "> **Honesty Disclaimer:** " + DATASET_DISCLAIMER,
        "",
        "## Model Comparison",
        "",
        "| Model | Status | Train Samples | Test Samples | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['model_name']} | {r['status']} | {r['training_samples']} | {r['testing_samples']} "
            f"| {r['accuracy']:.4f} | {r['precision_score']:.4f} | {r['recall_score']:.4f} "
            f"| {r['f1_score']:.4f} | {r['roc_auc'] if r['roc_auc'] is not None else 'N/A'} | {r['training_duration_sec']} |"
        )
    lines.append("")
    EVALUATION_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[REPORT] Wrote {EVALUATION_REPORT_JSON}")
    print(f"[REPORT] Wrote {EVALUATION_REPORT_MD}")


def main():
    set_seeds(SEED)
    device = get_device(prefer_mps=True)
    print("=" * 68)
    print(f"  LogZero 6-Model Training Pipeline (device={device}, seed={SEED})")
    print("=" * 68)

    init_db()
    print(f"[DB] Connected SQLite database: {DATABASE_PATH}")

    try:
        df, is_synthetic = load_or_create_dataset(DEFAULT_DATASET_PATH)
        dataset_name = DEFAULT_DATASET_PATH.name

        X = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
        y = df["label_id"].to_numpy(dtype=np.int32)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
        print(f"[TABULAR SPLIT] Train={len(X_train)} | Test={len(X_test)}")

        # Fast-path models (1, 2, 3)
        res_if = train_isolation_forest(X_train, X_test, y_test, dataset_name, is_synthetic)
        res_xgb = train_xgboost(X_train, y_train, X_test, y_test, dataset_name, is_synthetic)
        res_ae = train_autoencoder(X_train, y_train, X_test, y_test, device, dataset_name, is_synthetic)

        # Shared synthetic sequence split for fair BiLSTM-GRU vs Transformer comparison (4, 5)
        X_seq, len_seq, mask_seq, y_seq = generate_synthetic_sequences(n_sequences=1800, seq_len=SEQUENCE_LENGTH, seed=SEED)
        tr_idx, te_idx = train_test_split(np.arange(len(y_seq)), test_size=0.20, random_state=SEED, stratify=y_seq)
        print(f"\n[SEQUENCE SPLIT] Train={len(tr_idx)} | Test={len(te_idx)} | seq_len={SEQUENCE_LENGTH}")

        valid_tr_steps = X_seq[tr_idx][mask_seq[tr_idx]]
        seq_mean = valid_tr_steps.mean(axis=0).astype(np.float32)
        seq_scale = np.where(valid_tr_steps.std(axis=0) < 1e-8, 1.0, valid_tr_steps.std(axis=0)).astype(np.float32)

        X_seq_tr = _scale_sequences(X_seq[tr_idx], mask_seq[tr_idx], seq_mean, seq_scale)
        X_seq_te = _scale_sequences(X_seq[te_idx], mask_seq[te_idx], seq_mean, seq_scale)

        print("\n--- [4/6] Training BiLSTM-GRU Sequence Model ---")
        res_seq = train_sequence_model(
            model_name="BiLSTM-GRU",
            model=BiLSTMGRUClassifier(input_dim=len(FEATURE_NAMES), hidden_dim=64, num_classes=3),
            save_path=BILSTM_GRU_MODEL_PATH,
            meta_path=BILSTM_GRU_META_PATH,
            X_tr=X_seq_tr, len_tr=len_seq[tr_idx], mask_tr=mask_seq[tr_idx], y_tr=y_seq[tr_idx],
            X_te=X_seq_te, len_te=len_seq[te_idx], mask_te=mask_seq[te_idx], y_te=y_seq[te_idx],
            scaler_mean=seq_mean, scaler_scale=seq_scale,
            device=device, use_mask=False, epochs=22,
            description="PyTorch BiLSTM(64)->GRU(64)->Dense sequence classifier trained on synthetic multi-stage attack chains.",
        )

        print("\n--- [5/6] Training Compact Transformer Encoder ---")
        res_trf = train_sequence_model(
            model_name="Transformer",
            model=CompactTransformerClassifier(input_dim=len(FEATURE_NAMES), d_model=64, nhead=4, num_layers=2, num_classes=3),
            save_path=TRANSFORMER_MODEL_PATH,
            meta_path=TRANSFORMER_META_PATH,
            X_tr=X_seq_tr, len_tr=len_seq[tr_idx], mask_tr=mask_seq[tr_idx], y_tr=y_seq[tr_idx],
            X_te=X_seq_te, len_te=len_seq[te_idx], mask_te=mask_seq[te_idx], y_te=y_seq[te_idx],
            scaler_mean=seq_mean, scaler_scale=seq_scale,
            device=device, use_mask=True, epochs=24,
            description="Compact 2-layer, 4-head, d_model=64 Transformer encoder trained on the same sequence split as BiLSTM-GRU.",
        )

        # Graph campaign correlation model (6)
        res_gnn = train_gnn_gat(device)

        results = [res_if, res_xgb, res_ae, res_seq, res_trf, res_gnn]
        write_reports(results, dataset_name, is_synthetic, device)

        # Record ALL 6 rows in SQLite model_training_results
        db = SessionLocal()
        try:
            for r in results:
                rec = record_training_result(db, r)
                print(f"[DB] Recorded {r['model_name']} (id={rec.id}, status={rec.status}, acc={r['accuracy']})")
        finally:
            db.close()

        print("\n" + "=" * 68)
        print("  TRAINING COMPLETE: ALL 6 MODELS TRAINED, SAVED & RECORDED")
        print("  NOTE: Synthetic dataset metrics (not real-world accuracy).")
        print("=" * 68)
        return 0

    except Exception as exc:
        print(f"\n[ERROR] Training failed: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
