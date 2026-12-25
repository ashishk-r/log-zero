import hashlib
import json
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import (
    AUTOENCODER_META_PATH,
    AUTOENCODER_MODEL_PATH,
    BILSTM_GRU_META_PATH,
    BILSTM_GRU_MODEL_PATH,
    FAST_PATH_SCORE_THRESHOLD,
    GNN_META_PATH,
    GNN_MODEL_PATH,
    ISOLATION_FOREST_PATH,
    MODEL_METADATA_PATH,
    PROJECT_ROOT,
    SEQUENCE_LENGTH,
    THREAT_WEIGHTS_DEEP,
    THREAT_WEIGHTS_FAST,
    THREAT_WEIGHTS_LEGACY,
    TRANSFORMER_META_PATH,
    TRANSFORMER_MODEL_PATH,
    XGBOOST_MODEL_PATH,
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_models.feature_engineering import (
    CLASS_LABELS,
    FEATURE_NAMES,
    extract_features,
    features_dict_to_vector,
)


def _blend_weighted_score(components: Dict[str, Optional[float]], weights: Dict[str, float]) -> float:
    total_w = 0.0
    total_s = 0.0
    for key, w in weights.items():
        val = components.get(key)
        if val is not None and w > 0:
            total_w += w
            total_s += float(val) * w
    if total_w <= 0:
        return 0.0
    return round(min(100.0, max(0.0, total_s / total_w)), 1)


def _probs_to_risk(probs: Optional[Dict[str, float]]) -> Optional[float]:
    if not probs:
        return None
    return float(probs.get("SUSPICIOUS", 0.0) * 65.0 + probs.get("DANGEROUS", 0.0) * 100.0)


def _build_live_graph(
    current_event: Dict[str, Any],
    current_feat: Dict[str, float],
    recent_events: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[int], List[int]]:
    """
    Build a typed entity interaction graph from events in the last 10 minutes + current event.
    Nodes: users, hosts, processes, IPs
    Edges: login / spawn / connect relations
    Returns:
      node_features: (N, 20)
      adj: (N, N)
      edge_index: (2, E)
      node_labels: list of human-readable node strings like "user:ashish"
      current_edge_indices: indices of edges belonging to the current event
      related_alert_ids: alert ids linked to events in this graph window
    """
    type_idx = {"user": 0, "host": 1, "process": 2, "ip": 3}
    node_map: Dict[str, int] = {}
    node_labels: List[str] = []
    node_types: List[str] = []
    node_feat_accum: List[List[np.ndarray]] = []

    def ensure_node(ntype: str, raw_val: Any, feat_vec: np.ndarray) -> int:
        val = str(raw_val or "unknown").strip()[:64]
        key = f"{ntype}:{val}"
        if key not in node_map:
            idx = len(node_labels)
            node_map[key] = idx
            node_labels.append(key)
            node_types.append(ntype)
            node_feat_accum.append([])
        nid = node_map[key]
        node_feat_accum[nid].append(feat_vec)
        return nid

    edges_src: List[int] = []
    edges_dst: List[int] = []
    related_alert_ids: List[int] = []

    all_events = list(recent_events) + [{
        "id": -1,
        "alert_id": None,
        "username": current_event.get("username") or "system",
        "host": current_event.get("hostname") or current_event.get("source") or "local-host",
        "application_name": current_event.get("application_name") or current_event.get("event_type") or "event",
        "src_ip": current_event.get("dst_ip") or current_event.get("src_ip") or "127.0.0.1",
        "features_snapshot": current_feat,
        "_is_current": True,
    }]

    current_edge_indices: List[int] = []

    for ev in all_events:
        snap = ev.get("features_snapshot") or {}
        vec = np.array([float(snap.get(k, 0.0)) for k in FEATURE_NAMES], dtype=np.float32)

        u = ensure_node("user", ev.get("username") or "system", vec)
        h = ensure_node("host", ev.get("host") or "local-host", vec)
        p = ensure_node("process", ev.get("application_name") or "event", vec)
        ip = ensure_node("ip", ev.get("src_ip") or "127.0.0.1", vec)

        ev_edges = [(u, h), (h, p), (p, ip)]
        for s_id, d_id in ev_edges:
            if s_id == d_id:
                continue
            e_idx = len(edges_src)
            edges_src.append(s_id)
            edges_dst.append(d_id)
            if ev.get("_is_current"):
                current_edge_indices.append(e_idx)

        if ev.get("alert_id") is not None:
            aid = int(ev["alert_id"])
            if aid not in related_alert_ids:
                related_alert_ids.append(aid)

    n_nodes = len(node_labels)
    node_features = np.zeros((n_nodes, 20), dtype=np.float32)
    for i in range(n_nodes):
        node_features[i, type_idx[node_types[i]]] = 1.0
        node_features[i, 4:] = np.mean(node_feat_accum[i], axis=0)

    adj = np.eye(n_nodes, dtype=np.float32)
    for s_id, d_id in zip(edges_src, edges_dst):
        adj[s_id, d_id] = 1.0
        adj[d_id, s_id] = 1.0

    edge_index = (
        np.array([edges_src, edges_dst], dtype=np.int64)
        if edges_src
        else np.array([[0], [0]], dtype=np.int64)
    )
    return node_features, adj, edge_index, node_labels, current_edge_indices, related_alert_ids


class MLInferenceService:
    """
    Loads all 6 trained LogZero models with honest status reporting:
      Fast path (every event): Isolation Forest + XGBoost + Autoencoder
      Deep path (triggered when fast-path score > threshold or models disagree):
        BiLSTM-GRU + Compact Transformer + 2-Layer GAT GNN
    """

    def __init__(self):
        self.model_version: str = "3.0.0"
        self.device = None

        # Artifacts
        self.iso_artifact = None
        self.xgb_model = None
        self.ae_model = None
        self.ae_meta = None
        self.seq_model = None
        self.seq_meta = None
        self.trf_model = None
        self.trf_meta = None
        self.gnn_model = None
        self.gnn_meta = None

        # Honest status map
        self.statuses: Dict[str, Dict[str, Any]] = {}
        self.load_models()

    def _set_status(self, key: str, name: str, file_path: str, file_exists: bool, status: str, error: Optional[str] = None, tier: str = "fast"):
        self.statuses[key] = {
            "name": name,
            "tier": tier,
            "status": status,
            "file_exists": file_exists,
            "file_path": file_path,
            "error": error,
        }

    def load_models(self) -> Dict[str, Any]:
        # 1. Isolation Forest
        if not ISOLATION_FOREST_PATH.exists():
            self.iso_artifact = None
            self._set_status("isolation_forest", "Isolation Forest", "ml_models/saved_models/isolation_forest.joblib", False, "NOT TRAINED", "Model file not found", "fast")
        else:
            try:
                import joblib
                art = joblib.load(ISOLATION_FOREST_PATH)
                if "model" not in art or "scaler" not in art:
                    raise ValueError("Invalid Isolation Forest artifact")
                self.iso_artifact = art
                self._set_status("isolation_forest", "Isolation Forest", "ml_models/saved_models/isolation_forest.joblib", True, "TRAINED", None, "fast")
            except Exception as exc:
                self.iso_artifact = None
                self._set_status("isolation_forest", "Isolation Forest", "ml_models/saved_models/isolation_forest.joblib", True, "ERROR", str(exc), "fast")

        # 2. XGBoost Classifier
        if not XGBOOST_MODEL_PATH.exists():
            self.xgb_model = None
            self._set_status("xgboost", "XGBoost Classifier", "ml_models/saved_models/xgboost_classifier.json", False, "NOT TRAINED", "Model file not found", "fast")
        else:
            try:
                import xgboost as xgb
                m = xgb.XGBClassifier()
                m.load_model(str(XGBOOST_MODEL_PATH))
                self.xgb_model = m
                self._set_status("xgboost", "XGBoost Classifier", "ml_models/saved_models/xgboost_classifier.json", True, "TRAINED", None, "fast")
            except Exception as exc:
                self.xgb_model = None
                self._set_status("xgboost", "XGBoost Classifier", "ml_models/saved_models/xgboost_classifier.json", True, "ERROR", str(exc), "fast")

        # Load PyTorch once cleanly (CPU for ultra-low-latency <10ms single-event inference)
        try:
            import torch
            from ml_models.deep_models import (
                AttackCorrelationGAT,
                BiLSTMGRUClassifier,
                CompactTransformerClassifier,
                EventAutoencoder,
                GNN_NODE_FEAT_DIM,
            )
            self.device = torch.device("cpu")
        except Exception as exc:
            msg = f"PyTorch import failed: {exc}"
            self._set_status("autoencoder", "Autoencoder", "ml_models/saved_models/autoencoder.pt", AUTOENCODER_MODEL_PATH.exists(), "ERROR", msg, "fast")
            self._set_status("bilstm_gru", "BiLSTM-GRU", "ml_models/saved_models/bilstm_gru.pt", BILSTM_GRU_MODEL_PATH.exists(), "ERROR", msg, "deep")
            self._set_status("transformer", "Transformer", "ml_models/saved_models/transformer_encoder.pt", TRANSFORMER_MODEL_PATH.exists(), "ERROR", msg, "deep")
            self._set_status("gnn", "GNN (GAT)", "ml_models/saved_models/gnn_gat.pt", GNN_MODEL_PATH.exists(), "ERROR", msg, "deep")
            return self.get_status()

        # 3. Autoencoder
        ae_exists = AUTOENCODER_MODEL_PATH.exists() and AUTOENCODER_META_PATH.exists()
        if not ae_exists:
            self.ae_model = self.ae_meta = None
            self._set_status("autoencoder", "Autoencoder", "ml_models/saved_models/autoencoder.pt", AUTOENCODER_MODEL_PATH.exists(), "NOT TRAINED", "Model or meta file missing", "fast")
        else:
            try:
                meta = json.loads(AUTOENCODER_META_PATH.read_text(encoding="utf-8"))
                m = EventAutoencoder(input_dim=16).to(self.device)
                m.load_state_dict(torch.load(str(AUTOENCODER_MODEL_PATH), map_location=self.device))
                m.eval()
                self.ae_model = m
                self.ae_meta = meta
                self._set_status("autoencoder", "Autoencoder", "ml_models/saved_models/autoencoder.pt", True, "TRAINED", None, "fast")
            except Exception as exc:
                self.ae_model = self.ae_meta = None
                self._set_status("autoencoder", "Autoencoder", "ml_models/saved_models/autoencoder.pt", True, "ERROR", str(exc), "fast")

        # 4. BiLSTM-GRU
        seq_exists = BILSTM_GRU_MODEL_PATH.exists() and BILSTM_GRU_META_PATH.exists()
        if not seq_exists:
            self.seq_model = self.seq_meta = None
            self._set_status("bilstm_gru", "BiLSTM-GRU", "ml_models/saved_models/bilstm_gru.pt", BILSTM_GRU_MODEL_PATH.exists(), "NOT TRAINED", "Model or meta file missing", "deep")
        else:
            try:
                meta = json.loads(BILSTM_GRU_META_PATH.read_text(encoding="utf-8"))
                m = BiLSTMGRUClassifier(input_dim=16, hidden_dim=64, num_classes=3).to(self.device)
                m.load_state_dict(torch.load(str(BILSTM_GRU_MODEL_PATH), map_location=self.device))
                m.eval()
                self.seq_model = m
                self.seq_meta = meta
                self._set_status("bilstm_gru", "BiLSTM-GRU", "ml_models/saved_models/bilstm_gru.pt", True, "TRAINED", None, "deep")
            except Exception as exc:
                self.seq_model = self.seq_meta = None
                self._set_status("bilstm_gru", "BiLSTM-GRU", "ml_models/saved_models/bilstm_gru.pt", True, "ERROR", str(exc), "deep")

        # 5. Compact Transformer
        trf_exists = TRANSFORMER_MODEL_PATH.exists() and TRANSFORMER_META_PATH.exists()
        if not trf_exists:
            self.trf_model = self.trf_meta = None
            self._set_status("transformer", "Transformer", "ml_models/saved_models/transformer_encoder.pt", TRANSFORMER_MODEL_PATH.exists(), "NOT TRAINED", "Model or meta file missing", "deep")
        else:
            try:
                meta = json.loads(TRANSFORMER_META_PATH.read_text(encoding="utf-8"))
                m = CompactTransformerClassifier(input_dim=16, d_model=64, nhead=4, num_layers=2, num_classes=3).to(self.device)
                m.load_state_dict(torch.load(str(TRANSFORMER_MODEL_PATH), map_location=self.device))
                m.eval()
                self.trf_model = m
                self.trf_meta = meta
                self._set_status("transformer", "Transformer", "ml_models/saved_models/transformer_encoder.pt", True, "TRAINED", None, "deep")
            except Exception as exc:
                self.trf_model = self.trf_meta = None
                self._set_status("transformer", "Transformer", "ml_models/saved_models/transformer_encoder.pt", True, "ERROR", str(exc), "deep")

        # 6. GNN (2-Layer Dense GAT)
        gnn_exists = GNN_MODEL_PATH.exists() and GNN_META_PATH.exists()
        if not gnn_exists:
            self.gnn_model = self.gnn_meta = None
            self._set_status("gnn", "GNN (GAT)", "ml_models/saved_models/gnn_gat.pt", GNN_MODEL_PATH.exists(), "NOT TRAINED", "Model or meta file missing", "deep")
        else:
            try:
                meta = json.loads(GNN_META_PATH.read_text(encoding="utf-8"))
                m = AttackCorrelationGAT(node_feat_dim=GNN_NODE_FEAT_DIM, hidden_dim=16, n_heads=4).to(self.device)
                m.load_state_dict(torch.load(str(GNN_MODEL_PATH), map_location=self.device))
                m.eval()
                self.gnn_model = m
                self.gnn_meta = meta
                self._set_status("gnn", "GNN (GAT)", "ml_models/saved_models/gnn_gat.pt", True, "TRAINED", None, "deep")
            except Exception as exc:
                self.gnn_model = self.gnn_meta = None
                self._set_status("gnn", "GNN (GAT)", "ml_models/saved_models/gnn_gat.pt", True, "ERROR", str(exc), "deep")

        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        models_list = [
            {"key": k, **v}
            for k, v in self.statuses.items()
        ]
        return {
            **self.statuses,
            "models": models_list,
            "metadata_exists": MODEL_METADATA_PATH.exists(),
            "model_version": self.model_version,
            "fast_path_threshold": FAST_PATH_SCORE_THRESHOLD,
            "weights_fast": THREAT_WEIGHTS_FAST,
            "weights_deep": THREAT_WEIGHTS_DEEP,
            "feature_names": FEATURE_NAMES,
        }

    def predict(
        self,
        event_dict: Dict[str, Any],
        sequence_events: Optional[List[Dict[str, Any]]] = None,
        graph_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        import torch

        t0 = time.time()
        feat_dict = extract_features(event_dict)
        vec = features_dict_to_vector(feat_dict)
        X = np.array([vec], dtype=np.float32)

        # ---- FAST PATH: Isolation Forest + XGBoost + Autoencoder ----

        # 1. Isolation Forest
        iso_result = "NOT TRAINED"
        iso_score: Optional[float] = None
        iso_risk: Optional[float] = None
        is_iso_anomaly = False
        if self.iso_artifact is not None:
            try:
                X_s = self.iso_artifact["scaler"].transform(X)
                raw_pred = int(self.iso_artifact["model"].predict(X_s)[0])
                iso_score = round(float(self.iso_artifact["model"].decision_function(X_s)[0]), 5)
                is_iso_anomaly = raw_pred == -1
                iso_result = "Anomaly Detected" if is_iso_anomaly else "Normal"
                s_min = float(self.iso_artifact.get("score_min", -0.25))
                s_max = float(self.iso_artifact.get("score_max", 0.20))
                norm = (s_max - iso_score) / max(1e-6, s_max - s_min)
                iso_risk = round(float(max(0.0, min(100.0, norm * 100.0))), 2)
            except Exception as exc:
                iso_result = "ERROR"
                self.statuses["isolation_forest"]["error"] = str(exc)

        # 2. XGBoost Classifier
        xgb_prediction = "NOT TRAINED"
        xgb_confidence: Optional[float] = None
        xgb_probs: Optional[Dict[str, float]] = None
        if self.xgb_model is not None:
            try:
                probs = self.xgb_model.predict_proba(X)[0]
                xgb_probs = {CLASS_LABELS[i]: round(float(probs[i]), 4) for i in range(len(CLASS_LABELS))}
                top_idx = int(np.argmax(probs))
                xgb_prediction = CLASS_LABELS[top_idx]
                xgb_confidence = round(float(probs[top_idx]), 4)
            except Exception as exc:
                xgb_prediction = "ERROR"
                self.statuses["xgboost"]["error"] = str(exc)

        # 3. PyTorch Autoencoder
        ae_error: Optional[float] = None
        ae_is_anomaly = False
        ae_risk: Optional[float] = None
        ae_threshold: Optional[float] = None
        if self.ae_model is not None and self.ae_meta is not None:
            try:
                mean = np.array(self.ae_meta["scaler_mean"], dtype=np.float32)
                scale = np.where(np.array(self.ae_meta["scaler_scale"], dtype=np.float32) < 1e-8, 1.0, np.array(self.ae_meta["scaler_scale"], dtype=np.float32))
                ae_threshold = float(self.ae_meta["threshold"])
                err_min = float(self.ae_meta.get("err_min", 0.0))
                err_max = float(self.ae_meta.get("err_scale_max", max(ae_threshold * 4.0, 1.0)))
                x_ae = torch.from_numpy((X - mean) / scale).to(self.device)
                with torch.no_grad():
                    err = float(self.ae_model.reconstruction_errors(x_ae).item())
                ae_error = round(err, 5)
                ae_is_anomaly = err > ae_threshold
                # Log-smooth mapping so mild benign error stays low & huge error saturates cleanly at 100
                norm = (np.log1p(max(0.0, err - err_min))) / max(1e-6, np.log1p(max(1e-6, err_max - err_min)))
                ae_risk = round(float(max(0.0, min(100.0, norm * 100.0))), 2)
            except Exception as exc:
                self.statuses["autoencoder"]["error"] = str(exc)

        xgb_risk = _probs_to_risk(xgb_probs)
        fast_components = {
            "xgboost": xgb_risk,
            "isolation_forest": iso_risk,
            "autoencoder": ae_risk,
        }
        fast_weights = THREAT_WEIGHTS_FAST if ae_risk is not None else THREAT_WEIGHTS_LEGACY
        fast_score = _blend_weighted_score(fast_components, fast_weights)

        # Check model disagreement among fast-path models
        xgb_says_threat = xgb_prediction in ("SUSPICIOUS", "DANGEROUS")
        votes = []
        if xgb_prediction in ("BENIGN", "SUSPICIOUS", "DANGEROUS"):
            votes.append(xgb_says_threat)
        if self.iso_artifact is not None:
            votes.append(is_iso_anomaly)
        if self.ae_model is not None:
            votes.append(ae_is_anomaly)
        models_disagree = len(set(votes)) > 1

        # ---- DYNAMIC SWITCHING: Trigger Deep Path? ----
        trigger_deep = (
            fast_score > FAST_PATH_SCORE_THRESHOLD
            or models_disagree
        ) and any(m is not None for m in (self.seq_model, self.trf_model, self.gnn_model))

        seq_probs: Optional[Dict[str, float]] = None
        trf_probs: Optional[Dict[str, float]] = None
        gnn_score: Optional[float] = None
        campaign_id: Optional[str] = None
        correlated_entities: List[str] = []
        related_alert_ids: List[int] = []
        path_used = "FAST"

        if trigger_deep:
            path_used = "DEEP"

            # Build sequence tensor (last N-1 from SQLite + current event)
            hist_vecs: List[List[float]] = []
            for ev in (sequence_events or [])[-(SEQUENCE_LENGTH - 1):]:
                snap = ev.get("features_snapshot") or {}
                hist_vecs.append([float(snap.get(k, 0.0)) for k in FEATURE_NAMES])
            hist_vecs.append(vec)
            actual_len = len(hist_vecs)

            def _run_seq(model, meta, use_mask: bool):
                mean = np.array(meta["scaler_mean"], dtype=np.float32)
                scale = np.where(np.array(meta["scaler_scale"], dtype=np.float32) < 1e-8, 1.0, np.array(meta["scaler_scale"], dtype=np.float32))
                arr = np.zeros((1, SEQUENCE_LENGTH, len(FEATURE_NAMES)), dtype=np.float32)
                mask = np.zeros((1, SEQUENCE_LENGTH), dtype=bool)
                seq_np = (np.array(hist_vecs, dtype=np.float32) - mean) / scale
                arr[0, :actual_len, :] = seq_np
                mask[0, :actual_len] = True
                tx = torch.from_numpy(arr).to(self.device)
                with torch.no_grad():
                    if use_mask:
                        logits = model(tx, mask=torch.from_numpy(mask).to(self.device))
                    else:
                        logits = model(tx, lengths=torch.tensor([actual_len], dtype=torch.long, device=self.device))
                    p = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                return {CLASS_LABELS[i]: round(float(p[i]), 4) for i in range(len(CLASS_LABELS))}

            # 4. BiLSTM-GRU
            if self.seq_model is not None and self.seq_meta is not None:
                try:
                    seq_probs = _run_seq(self.seq_model, self.seq_meta, use_mask=False)
                except Exception as exc:
                    self.statuses["bilstm_gru"]["error"] = str(exc)

            # 5. Compact Transformer
            if self.trf_model is not None and self.trf_meta is not None:
                try:
                    trf_probs = _run_seq(self.trf_model, self.trf_meta, use_mask=True)
                except Exception as exc:
                    self.statuses["transformer"]["error"] = str(exc)

            # 6. Pure-PyTorch 2-Layer GAT GNN
            if self.gnn_model is not None and self.gnn_meta is not None:
                try:
                    nf, adj, ei, node_labels, cur_edges, rel_alerts = _build_live_graph(
                        current_event=event_dict,
                        current_feat=feat_dict,
                        recent_events=graph_events or [],
                    )
                    ev_mean = np.array(self.gnn_meta["event_feat_mean"], dtype=np.float32)
                    ev_scale = np.where(np.array(self.gnn_meta["event_feat_scale"], dtype=np.float32) < 1e-8, 1.0, np.array(self.gnn_meta["event_feat_scale"], dtype=np.float32))
                    nf_scaled = nf.copy()
                    nf_scaled[:, 4:] = (nf_scaled[:, 4:] - ev_mean) / ev_scale

                    with torch.no_grad():
                        logits = self.gnn_model(
                            torch.from_numpy(nf_scaled).to(self.device),
                            torch.from_numpy(adj).to(self.device),
                            torch.from_numpy(ei).to(self.device),
                        )
                        edge_probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

                    if cur_edges:
                        gnn_prob = float(np.max(edge_probs[cur_edges]))
                    else:
                        gnn_prob = float(np.max(edge_probs))
                    gnn_score = round(min(100.0, max(0.0, gnn_prob * 100.0)), 1)
                    related_alert_ids = rel_alerts[:20]

                    # Gather correlated entities connected to the current event's IP/user/process
                    correlated_entities = node_labels[:25]
                    if gnn_score >= 45.0:
                        seed_str = "|".join(sorted(set([
                            str(event_dict.get("src_ip") or "local"),
                            str(event_dict.get("username") or "system"),
                        ])))
                        digest = hashlib.sha1(seed_str.encode("utf-8")).hexdigest()[:6].upper()
                        campaign_id = f"CAMP-{digest}"
                except Exception as exc:
                    self.statuses["gnn"]["error"] = str(exc)

        # ---- FINAL THREAT SCORE BLENDING ----
        if path_used == "DEEP":
            all_components = {
                "xgboost": xgb_risk,
                "isolation_forest": iso_risk,
                "autoencoder": ae_risk,
                "bilstm_gru": _probs_to_risk(seq_probs),
                "transformer": _probs_to_risk(trf_probs),
                "gnn": gnn_score,
            }
            threat_score = _blend_weighted_score(all_components, THREAT_WEIGHTS_DEEP)
        else:
            threat_score = fast_score

        # Final classification
        if xgb_prediction in ("BENIGN", "SUSPICIOUS", "DANGEROUS"):
            final_classification = xgb_prediction
            if final_classification == "BENIGN" and threat_score >= 65.0:
                final_classification = "DANGEROUS"
            elif final_classification == "BENIGN" and (threat_score >= 40.0 or (is_iso_anomaly and (iso_risk or 0) >= 78.0)):
                final_classification = "SUSPICIOUS"
            elif final_classification == "SUSPICIOUS" and threat_score >= 78.0:
                final_classification = "DANGEROUS"
        elif is_iso_anomaly or ae_is_anomaly:
            final_classification = "SUSPICIOUS"
        elif self.iso_artifact is not None or self.ae_model is not None:
            final_classification = "BENIGN"
        else:
            final_classification = "UNSCORED"

        active_names = ["IF", "XGB"] if self.iso_artifact and self.xgb_model else []
        if self.ae_model is not None:
            active_names.append("AE")
        if path_used == "DEEP":
            if seq_probs is not None:
                active_names.append("BiLSTM-GRU")
            if trf_probs is not None:
                active_names.append("Transformer")
            if gnn_score is not None:
                active_names.append("GNN-GAT")
        model_name_str = " + ".join(active_names) if active_names else "NONE (NOT TRAINED)"

        is_anomaly_any = bool(is_iso_anomaly or ae_is_anomaly)
        confidence = xgb_confidence if xgb_confidence is not None else 0.0
        if path_used == "DEEP" and (seq_probs or trf_probs):
            confs = [c for c in [
                xgb_confidence,
                max(seq_probs.values()) if seq_probs else None,
                max(trf_probs.values()) if trf_probs else None,
            ] if c is not None]
            if confs:
                confidence = round(float(sum(confs) / len(confs)), 4)

        reasons = []
        if feat_dict["auth_failed_flag"] > 0:
            reasons.append(f"auth failure (window={int(feat_dict['auth_failure_count_window'])})")
        if feat_dict["suspicious_keyword_count"] > 0:
            reasons.append(f"{int(feat_dict['suspicious_keyword_count'])} suspicious keyword(s)")
        if feat_dict["suspicious_process_flag"] > 0:
            reasons.append("high-risk process")
        if feat_dict["is_privileged"] > 0:
            reasons.append("privileged context")
        if is_iso_anomaly:
            reasons.append(f"IF anomaly ({iso_score})")
        if ae_is_anomaly:
            reasons.append(f"AE error {ae_error} > thr {round(ae_threshold or 0, 4)}")
        if campaign_id:
            reasons.append(f"GNN campaign {campaign_id} (score={gnn_score})")
        if not reasons:
            reasons.append("matches baseline normal profile")

        explanation = (
            f"[{path_used} PATH] IF={iso_result} | XGB={xgb_prediction} | "
            f"AE={'Anomaly' if ae_is_anomaly else 'Normal' if ae_error is not None else 'N/A'} | "
            + (f"BiLSTM-GRU={max(seq_probs, key=seq_probs.get)} | " if seq_probs else "")
            + (f"Transformer={max(trf_probs, key=trf_probs.get)} | " if trf_probs else "")
            + (f"GNN={gnn_score}/100 | " if gnn_score is not None else "")
            + f"Score={threat_score}/100. Signals: {'; '.join(reasons)}."
        )

        latency_ms = round((time.time() - t0) * 1000.0, 2)

        return {
            "isolation_forest_result": iso_result,
            "isolation_forest_score": iso_score,
            "isolation_forest_risk": iso_risk,
            "is_anomaly": is_anomaly_any,
            "xgboost_prediction": xgb_prediction,
            "xgboost_confidence": xgb_confidence,
            "xgboost_probabilities": xgb_probs,
            "ae_error": ae_error,
            "ae_is_anomaly": ae_is_anomaly,
            "ae_risk": ae_risk,
            "ae_threshold": round(ae_threshold, 5) if ae_threshold is not None else None,
            "reconstruction_anomaly": {
                "reconstruction_error": ae_error,
                "threshold": round(ae_threshold, 5) if ae_threshold is not None else None,
                "is_anomaly": ae_is_anomaly,
                "risk_score": ae_risk,
            },
            "seq_probs": seq_probs,
            "transformer_probs": trf_probs,
            "gnn_score": gnn_score,
            "campaign_id": campaign_id,
            "correlated_entities": correlated_entities,
            "related_alert_ids": related_alert_ids,
            "gnn_correlation": {
                "gnn_score": gnn_score,
                "campaign_detected": bool(campaign_id),
                "campaign_id": campaign_id,
                "correlated_entities": correlated_entities,
                "related_alert_ids": related_alert_ids,
            },
            "path_used": path_used,
            "confidence": confidence,
            "final_classification": final_classification,
            "threat_score": threat_score,
            "model_name": model_name_str,
            "model_version": self.model_version,
            "inference_latency_ms": latency_ms,
            "features_snapshot": feat_dict,
            "explanation": explanation,
            "explainable_ai": {
                "path_used": path_used,
                "disagreement_triggered_deep": bool(models_disagree),
                "fast_path_score": fast_score,
                "signals": reasons,
                "summary": explanation,
            },
        }


_ml_service: Optional[MLInferenceService] = None


def get_ml_service() -> MLInferenceService:
    global _ml_service
    if _ml_service is None:
        _ml_service = MLInferenceService()
    return _ml_service
