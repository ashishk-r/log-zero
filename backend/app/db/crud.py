import csv
import io
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any, List, Tuple
from sqlalchemy import func, or_, desc, asc, text
from sqlalchemy.orm import Session

from app.db.models import (
    SystemEvent,
    ApplicationEvent,
    AuthenticationEvent,
    NetworkEvent,
    MLPrediction,
    SecurityAlert,
    ModelTrainingResult,
    AnalystFeedback,
    IncidentReport,
    ResponseAction,
)
from app.db.schemas import (
    EventIngestRequest,
    AlertUpdateRequest,
    AnalystFeedbackCreate,
    IncidentReportCreate,
    IncidentReportUpdate,
)


def _ensure_utc(dt: Optional[datetime]) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def serialize_dt(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _sanitize_csv_cell(value: Any) -> Any:
    """Prevent spreadsheet formula injection in exported CSV files."""
    if value is None:
        return ""
    text_val = str(value)
    if text_val and text_val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text_val
    return text_val


def count_recent_auth_failures(
    db: Session,
    username: Optional[str] = None,
    src_ip: Optional[str] = None,
    window_minutes: int = 10,
) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
    q = db.query(func.count(AuthenticationEvent.id)).filter(
        AuthenticationEvent.auth_status.in_(["FAILED", "LOCKOUT"]),
        AuthenticationEvent.timestamp >= cutoff,
    )
    if username and src_ip:
        q = q.filter(
            or_(
                AuthenticationEvent.username == username,
                AuthenticationEvent.src_ip == src_ip,
            )
        )
    elif username:
        q = q.filter(AuthenticationEvent.username == username)
    elif src_ip:
        q = q.filter(AuthenticationEvent.src_ip == src_ip)
    return int(q.scalar() or 0)


def create_category_event(
    db: Session,
    payload: EventIngestRequest,
    threat_score: float,
    prediction_result: str,
    model_name: str,
    model_version: str,
    parsed_template: Optional[str] = None,
) -> Tuple[str, Any]:
    ts = _ensure_utc(payload.timestamp)
    category = (payload.event_category or "system").lower()

    if category == "application":
        rec = ApplicationEvent(
            timestamp=ts,
            event_type=payload.event_type or "PROCESS_ACTIVITY",
            description=payload.description,
            source=payload.source or "laptop_agent",
            threat_score=threat_score,
            prediction_result=prediction_result,
            model_name=model_name,
            model_version=model_version,
            application_name=payload.application_name or "unknown",
            process_id=payload.process_id,
            parent_pid=payload.parent_pid,
            username=payload.username,
            command_line=payload.command_line,
            executable_path=payload.executable_path,
            action=payload.action or "PROCESS_OBSERVED",
            cpu_percent=payload.cpu_percent,
            memory_mb=payload.memory_mb,
            is_privileged=bool(payload.is_privileged),
            raw_log=payload.raw_log or payload.description,
        )
        table_name = "application_events"
    elif category == "authentication":
        rec = AuthenticationEvent(
            timestamp=ts,
            event_type=payload.event_type or "AUTH_EVENT",
            description=payload.description,
            source=payload.source or "laptop_agent",
            threat_score=threat_score,
            prediction_result=prediction_result,
            model_name=model_name,
            model_version=model_version,
            username=payload.username or "unknown",
            auth_status=(payload.auth_status or "FAILED").upper(),
            auth_method=payload.auth_method,
            src_ip=payload.src_ip,
            dst_host=payload.dst_host or payload.hostname,
            failure_count_window=int(payload.failure_count_window or 0),
            is_privileged=bool(payload.is_privileged),
            raw_log=payload.raw_log or payload.description,
        )
        table_name = "authentication_events"
    elif category == "network":
        rec = NetworkEvent(
            timestamp=ts,
            event_type=payload.event_type or "NETWORK_CONNECTION",
            description=payload.description,
            source=payload.source or "laptop_agent",
            threat_score=threat_score,
            prediction_result=prediction_result,
            model_name=model_name,
            model_version=model_version,
            protocol=payload.protocol,
            src_ip=payload.src_ip,
            src_port=payload.src_port,
            dst_ip=payload.dst_ip,
            dst_port=payload.dst_port,
            connection_status=payload.connection_status,
            process_name=payload.application_name,
            process_id=payload.process_id,
            direction=payload.direction or "OUTBOUND",
            bytes_sent=payload.bytes_sent,
            bytes_recv=payload.bytes_recv,
            raw_log=payload.raw_log or payload.description,
        )
        table_name = "network_events"
    else:
        severity = payload.severity or (
            "CRITICAL" if prediction_result == "DANGEROUS" else "WARNING" if prediction_result == "SUSPICIOUS" else "INFO"
        )
        rec = SystemEvent(
            timestamp=ts,
            event_type=payload.event_type or "SYSTEM_EVENT",
            description=payload.description,
            source=payload.source or "laptop_agent",
            threat_score=threat_score,
            prediction_result=prediction_result,
            model_name=model_name,
            model_version=model_version,
            hostname=payload.hostname,
            os_name=payload.os_name,
            severity=severity,
            cpu_percent=payload.cpu_percent,
            memory_percent=payload.memory_percent,
            disk_percent=payload.disk_percent,
            raw_log=payload.raw_log or payload.description,
            parsed_template=parsed_template,
            extra_metadata=payload.extra_metadata,
        )
        table_name = "system_events"

    db.add(rec)
    db.flush()
    return table_name, rec


def create_prediction_record(
    db: Session,
    payload: EventIngestRequest,
    linked_table: str,
    linked_event_id: int,
    inference_out: Dict[str, Any],
    parsed_template: Optional[str] = None,
) -> MLPrediction:
    ts = _ensure_utc(payload.timestamp)
    pred = MLPrediction(
        timestamp=ts,
        event_type=payload.event_type,
        event_category=(payload.event_category or "system").lower(),
        description=payload.description,
        source=payload.source,
        linked_table=linked_table,
        linked_event_id=linked_event_id,
        application_name=payload.application_name,
        username=payload.username,
        src_ip=payload.src_ip,
        isolation_forest_result=inference_out.get("isolation_forest_result"),
        isolation_forest_score=inference_out.get("isolation_forest_score"),
        isolation_forest_risk=inference_out.get("isolation_forest_risk"),
        is_anomaly=bool(inference_out.get("is_anomaly", False)),
        xgboost_prediction=inference_out.get("xgboost_prediction"),
        xgboost_confidence=inference_out.get("xgboost_confidence"),
        xgboost_probabilities=inference_out.get("xgboost_probabilities"),
        final_classification=inference_out["final_classification"],
        prediction_result=inference_out["final_classification"],
        threat_score=inference_out["threat_score"],
        model_name=inference_out["model_name"],
        model_version=inference_out["model_version"],
        inference_latency_ms=inference_out.get("inference_latency_ms"),
        parsed_template=parsed_template,
        features_snapshot=inference_out.get("features_snapshot"),
        explanation=inference_out.get("explanation"),
        ae_error=inference_out.get("ae_error"),
        ae_is_anomaly=bool(inference_out.get("ae_is_anomaly", False)),
        ae_risk=inference_out.get("ae_risk"),
        seq_probs=inference_out.get("seq_probs"),
        transformer_probs=inference_out.get("transformer_probs"),
        gnn_score=inference_out.get("gnn_score"),
        campaign_id=inference_out.get("campaign_id"),
        correlated_entities=inference_out.get("correlated_entities"),
        path_used=inference_out.get("path_used"),
    )
    db.add(pred)
    db.flush()
    return pred


def create_alert_if_needed(
    db: Session,
    pred: MLPrediction,
    payload: EventIngestRequest,
) -> Optional[SecurityAlert]:
    classification = pred.final_classification
    if classification not in ("SUSPICIOUS", "DANGEROUS"):
        return None

    score = pred.threat_score or 0.0
    if classification == "DANGEROUS":
        severity = "CRITICAL" if score >= 85 else "HIGH"
    else:
        severity = "MEDIUM" if score >= 45 else "LOW"

    app_part = f" ({payload.application_name})" if payload.application_name else ""
    title = f"{classification}: {payload.event_type}{app_part}"

    alert = SecurityAlert(
        timestamp=pred.timestamp,
        event_type=payload.event_type,
        description=payload.description,
        source=payload.source,
        prediction_id=pred.id,
        severity=severity,
        status="OPEN",
        title=title[:220],
        application_name=payload.application_name,
        src_ip=payload.src_ip,
        username=payload.username,
        threat_score=pred.threat_score,
        prediction_result=classification,
        model_name=pred.model_name,
        model_version=pred.model_version,
    )
    db.add(alert)
    db.flush()

    # Record safe advisory response actions (never silently kills real OS processes)
    action_type = "SOC_TICKET_AND_ESCALATION" if classification == "DANGEROUS" else "ANALYST_REVIEW_QUEUE"
    target = payload.src_ip or payload.application_name or payload.hostname or "local-host"
    action = ResponseAction(
        timestamp=pred.timestamp,
        event_type="SOAR_RESPONSE",
        description=f"Automated advisory playbook recorded for alert #{alert.id}",
        source="soar_engine",
        alert_id=alert.id,
        action_type=action_type,
        target=str(target)[:180],
        execution_mode="ADVISORY_LOGGED",
        status="RECORDED",
        threat_score=pred.threat_score,
        prediction_result=classification,
        model_name=pred.model_name,
        model_version=pred.model_version,
        details=f"Threat classification={classification}, score={score:.1f}/100. Recommended action: inspect process/source and confirm alert verdict.",
    )
    db.add(action)
    db.flush()
    return alert


def record_training_result(db: Session, data: Dict[str, Any]) -> ModelTrainingResult:
    rec = ModelTrainingResult(
        timestamp=datetime.now(timezone.utc),
        event_type="MODEL_TRAINING",
        description=data.get("description", f"Training run for {data.get('model_name')}"),
        source="training_pipeline",
        threat_score=None,
        prediction_result=data.get("status", "TRAINED"),
        model_name=data.get("model_name"),
        model_version=data.get("model_version", "1.0.0"),
        status=data.get("status", "TRAINED"),
        dataset_name=data.get("dataset_name", "logzero_synthetic_dataset.csv"),
        is_synthetic_dataset=bool(data.get("is_synthetic_dataset", True)),
        dataset_disclaimer=data.get(
            "dataset_disclaimer",
            "Evaluated on controlled synthetic scenarios; metrics do not represent real-world cybersecurity performance.",
        ),
        training_samples=int(data.get("training_samples", 0)),
        testing_samples=int(data.get("testing_samples", 0)),
        feature_count=int(data.get("feature_count", 0)),
        accuracy=data.get("accuracy"),
        precision_score=data.get("precision_score"),
        recall_score=data.get("recall_score"),
        f1_score=data.get("f1_score"),
        roc_auc=data.get("roc_auc"),
        confusion_matrix=data.get("confusion_matrix"),
        class_labels=data.get("class_labels"),
        per_class_metrics=data.get("per_class_metrics"),
        hyperparameters=data.get("hyperparameters"),
        model_file_path=data.get("model_file_path"),
        training_duration_sec=data.get("training_duration_sec"),
        error_message=data.get("error_message"),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def query_predictions(
    db: Session,
    limit: int = 100,
    offset: int = 0,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    model_filter: Optional[str] = None,
    category: Optional[str] = None,
    classification: Optional[str] = None,
    source: Optional[str] = None,
    search: Optional[str] = None,
) -> Dict[str, Any]:
    q = db.query(MLPrediction)

    if date_from:
        try:
            dt_from = datetime.fromisoformat(date_from.replace("Z", "+00:00"))
            q = q.filter(MLPrediction.timestamp >= dt_from)
        except ValueError:
            pass
    if date_to:
        try:
            dt_to = datetime.fromisoformat(date_to.replace("Z", "+00:00"))
            if len(date_to) == 10:  # YYYY-MM-DD -> inclusive end of day
                dt_to = dt_to + timedelta(days=1)
            q = q.filter(MLPrediction.timestamp <= dt_to)
        except ValueError:
            pass
    if model_filter and model_filter.lower() != "all":
        mf = model_filter.lower()
        if "isolation" in mf:
            q = q.filter(MLPrediction.isolation_forest_result.isnot(None))
            if "anomaly" in mf:
                q = q.filter(MLPrediction.is_anomaly.is_(True))
        elif "xgboost" in mf:
            q = q.filter(MLPrediction.xgboost_prediction.isnot(None))
        else:
            q = q.filter(MLPrediction.model_name.ilike(f"%{model_filter}%"))
    if category and category.lower() != "all":
        q = q.filter(MLPrediction.event_category == category.lower())
    if classification and classification.lower() != "all":
        q = q.filter(MLPrediction.final_classification == classification.upper())
    if source and source.lower() != "all":
        q = q.filter(MLPrediction.source == source)
    if search:
        pattern = f"%{search}%"
        q = q.filter(
            or_(
                MLPrediction.description.ilike(pattern),
                MLPrediction.application_name.ilike(pattern),
                MLPrediction.event_type.ilike(pattern),
                MLPrediction.source.ilike(pattern),
                MLPrediction.username.ilike(pattern),
                MLPrediction.src_ip.ilike(pattern),
            )
        )

    total = q.count()
    items = q.order_by(desc(MLPrediction.timestamp), desc(MLPrediction.id)).offset(offset).limit(limit).all()
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [prediction_to_dict(item) for item in items],
    }


def prediction_to_dict(p: MLPrediction) -> Dict[str, Any]:
    return {
        "id": p.id,
        "timestamp": serialize_dt(p.timestamp),
        "event_type": p.event_type,
        "event_category": p.event_category,
        "description": p.description,
        "source": p.source,
        "application_name": p.application_name,
        "username": p.username,
        "src_ip": p.src_ip,
        "linked_table": p.linked_table,
        "linked_event_id": p.linked_event_id,
        "isolation_forest_result": p.isolation_forest_result,
        "isolation_forest_score": p.isolation_forest_score,
        "isolation_forest_risk": p.isolation_forest_risk,
        "is_anomaly": bool(p.is_anomaly),
        "xgboost_prediction": p.xgboost_prediction,
        "xgboost_confidence": p.xgboost_confidence,
        "xgboost_probabilities": p.xgboost_probabilities,
        "final_classification": p.final_classification,
        "prediction_result": p.prediction_result,
        "threat_score": p.threat_score,
        "model_name": p.model_name,
        "model_version": p.model_version,
        "inference_latency_ms": p.inference_latency_ms,
        "parsed_template": p.parsed_template,
        "explanation": p.explanation,
        "ae_error": p.ae_error,
        "ae_is_anomaly": bool(p.ae_is_anomaly) if p.ae_is_anomaly is not None else False,
        "ae_risk": p.ae_risk,
        "seq_probs": p.seq_probs,
        "transformer_probs": p.transformer_probs,
        "gnn_score": p.gnn_score,
        "campaign_id": p.campaign_id,
        "correlated_entities": p.correlated_entities or [],
        "path_used": p.path_used or "FAST",
    }


def fetch_recent_sequence_events(
    db: Session,
    username: Optional[str] = None,
    src_ip: Optional[str] = None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Fetch the last N-1 events for the same user/host/IP ordered chronologically (oldest -> newest)."""
    q = db.query(MLPrediction).filter(MLPrediction.features_snapshot.isnot(None))
    if username and src_ip:
        q = q.filter(or_(MLPrediction.username == username, MLPrediction.src_ip == src_ip))
    elif username:
        q = q.filter(MLPrediction.username == username)
    elif src_ip:
        q = q.filter(MLPrediction.src_ip == src_ip)
    rows = q.order_by(desc(MLPrediction.timestamp), desc(MLPrediction.id)).limit(limit).all()
    rows.reverse()
    return [
        {
            "id": r.id,
            "timestamp": serialize_dt(r.timestamp),
            "features_snapshot": r.features_snapshot,
            "event_category": r.event_category,
            "event_type": r.event_type,
        }
        for r in rows
    ]


def fetch_recent_graph_window(
    db: Session,
    window_minutes: int = 10,
    limit: int = 80,
) -> List[Dict[str, Any]]:
    """Fetch recent events in the last window_minutes for constructing the GNN entity interaction graph."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
    rows = (
        db.query(MLPrediction)
        .filter(MLPrediction.timestamp >= cutoff)
        .order_by(desc(MLPrediction.timestamp), desc(MLPrediction.id))
        .limit(limit)
        .all()
    )
    rows.reverse()
    pred_ids = [r.id for r in rows]
    alert_map: Dict[int, int] = {}
    if pred_ids:
        alerts = (
            db.query(SecurityAlert.id, SecurityAlert.prediction_id)
            .filter(SecurityAlert.prediction_id.in_(pred_ids))
            .all()
        )
        for a_id, p_id in alerts:
            if p_id is not None:
                alert_map[int(p_id)] = int(a_id)

    return [
        {
            "id": r.id,
            "alert_id": alert_map.get(r.id),
            "username": r.username or "system",
            "host": r.source or "local-host",
            "application_name": r.application_name or r.event_type,
            "src_ip": r.src_ip or "127.0.0.1",
            "features_snapshot": r.features_snapshot,
            "final_classification": r.final_classification,
            "threat_score": r.threat_score or 0.0,
        }
        for r in rows
    ]


def get_correlated_campaigns(db: Session, limit: int = 25) -> List[Dict[str, Any]]:
    """Aggregate detected attack campaigns & correlated entities from ml_predictions and security_alerts."""
    rows = (
        db.query(MLPrediction)
        .filter(MLPrediction.campaign_id.isnot(None))
        .order_by(desc(MLPrediction.timestamp), desc(MLPrediction.id))
        .limit(250)
        .all()
    )
    if not rows:
        return []

    pred_ids = [r.id for r in rows]
    alerts_by_pred: Dict[int, List[int]] = {}
    for a_id, p_id in (
        db.query(SecurityAlert.id, SecurityAlert.prediction_id)
        .filter(SecurityAlert.prediction_id.in_(pred_ids))
        .all()
    ):
        if p_id is not None:
            alerts_by_pred.setdefault(int(p_id), []).append(int(a_id))

    campaigns: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        cid = r.campaign_id
        c = campaigns.setdefault(
            cid,
            {
                "campaign_id": cid,
                "event_count": 0,
                "max_gnn_score": 0.0,
                "max_threat_score": 0.0,
                "last_seen": serialize_dt(r.timestamp),
                "entities": set(),
                "alert_ids": set(),
                "event_types": set(),
            },
        )
        c["event_count"] += 1
        c["max_gnn_score"] = max(c["max_gnn_score"], float(r.gnn_score or 0.0))
        c["max_threat_score"] = max(c["max_threat_score"], float(r.threat_score or 0.0))
        for ent in (r.correlated_entities or []):
            c["entities"].add(str(ent))
        for aid in alerts_by_pred.get(r.id, []):
            c["alert_ids"].add(aid)
        if r.event_type:
            c["event_types"].add(r.event_type)

    out = [
        {
            "campaign_id": c["campaign_id"],
            "event_count": c["event_count"],
            "max_gnn_score": round(c["max_gnn_score"], 1),
            "max_threat_score": round(c["max_threat_score"], 1),
            "last_seen": c["last_seen"],
            "correlated_entities": sorted(c["entities"])[:20],
            "related_alert_ids": sorted(c["alert_ids"])[:20],
            "event_types": sorted(c["event_types"])[:10],
        }
        for c in campaigns.values()
    ]
    out.sort(key=lambda x: (x["max_gnn_score"], x["event_count"]), reverse=True)
    return out[:limit]


def alert_to_dict(a: SecurityAlert) -> Dict[str, Any]:
    return {
        "id": a.id,
        "timestamp": serialize_dt(a.timestamp),
        "event_type": a.event_type,
        "description": a.description,
        "source": a.source,
        "prediction_id": a.prediction_id,
        "severity": a.severity,
        "status": a.status,
        "title": a.title,
        "application_name": a.application_name,
        "src_ip": a.src_ip,
        "username": a.username,
        "threat_score": a.threat_score,
        "prediction_result": a.prediction_result,
        "model_name": a.model_name,
        "model_version": a.model_version,
        "assigned_to": a.assigned_to,
        "investigation_notes": a.investigation_notes,
        "updated_at": serialize_dt(a.updated_at),
    }


def training_to_dict(t: ModelTrainingResult) -> Dict[str, Any]:
    return {
        "id": t.id,
        "timestamp": serialize_dt(t.timestamp),
        "event_type": t.event_type,
        "description": t.description,
        "source": t.source,
        "model_name": t.model_name,
        "model_version": t.model_version,
        "status": t.status,
        "dataset_name": t.dataset_name,
        "is_synthetic_dataset": bool(t.is_synthetic_dataset),
        "dataset_disclaimer": t.dataset_disclaimer,
        "training_samples": t.training_samples,
        "testing_samples": t.testing_samples,
        "feature_count": t.feature_count,
        "accuracy": t.accuracy,
        "precision_score": t.precision_score,
        "recall_score": t.recall_score,
        "f1_score": t.f1_score,
        "roc_auc": t.roc_auc,
        "confusion_matrix": t.confusion_matrix,
        "class_labels": t.class_labels,
        "per_class_metrics": t.per_class_metrics,
        "hyperparameters": t.hyperparameters,
        "model_file_path": t.model_file_path,
        "training_duration_sec": t.training_duration_sec,
        "error_message": t.error_message,
    }


def update_alert(db: Session, alert_id: int, update: AlertUpdateRequest) -> Optional[SecurityAlert]:
    alert = db.query(SecurityAlert).filter(SecurityAlert.id == alert_id).first()
    if not alert:
        return None
    if update.status is not None:
        alert.status = update.status.upper()
    if update.assigned_to is not None:
        alert.assigned_to = update.assigned_to
    if update.investigation_notes is not None:
        alert.investigation_notes = update.investigation_notes
    if update.severity is not None:
        alert.severity = update.severity.upper()
    alert.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(alert)
    return alert


def create_feedback(db: Session, payload: AnalystFeedbackCreate) -> AnalystFeedback:
    rec = AnalystFeedback(
        timestamp=datetime.now(timezone.utc),
        event_type="ANALYST_FEEDBACK",
        description=payload.comments or f"Analyst verdict: {payload.verdict}",
        source="analyst_ui",
        alert_id=payload.alert_id,
        prediction_id=payload.prediction_id,
        analyst_name=payload.analyst_name,
        verdict=payload.verdict.upper(),
        corrected_label=payload.corrected_label.upper() if payload.corrected_label else None,
        comments=payload.comments,
        prediction_result=payload.corrected_label.upper() if payload.corrected_label else payload.verdict.upper(),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def create_incident(db: Session, payload: IncidentReportCreate) -> IncidentReport:
    code = f"INC-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    rec = IncidentReport(
        timestamp=datetime.now(timezone.utc),
        event_type="INCIDENT_REPORT",
        description=payload.description,
        source="analyst_ui",
        alert_id=payload.alert_id,
        incident_code=code,
        title=payload.title,
        severity=payload.severity.upper(),
        status="OPEN",
        investigator=payload.investigator,
        root_cause=payload.root_cause,
        remediation_summary=payload.remediation_summary,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def update_incident(db: Session, incident_id: int, payload: IncidentReportUpdate) -> Optional[IncidentReport]:
    rec = db.query(IncidentReport).filter(IncidentReport.id == incident_id).first()
    if not rec:
        return None
    if payload.status is not None:
        rec.status = payload.status.upper()
        if rec.status == "CLOSED":
            rec.closed_at = datetime.now(timezone.utc)
    if payload.investigator is not None:
        rec.investigator = payload.investigator
    if payload.root_cause is not None:
        rec.root_cause = payload.root_cause
    if payload.remediation_summary is not None:
        rec.remediation_summary = payload.remediation_summary
    db.commit()
    db.refresh(rec)
    return rec


def get_latest_training_results(db: Session) -> List[Dict[str, Any]]:
    rows = (
        db.query(ModelTrainingResult)
        .order_by(desc(ModelTrainingResult.timestamp), desc(ModelTrainingResult.id))
        .all()
    )
    seen = set()
    latest = []
    for row in rows:
        key = row.model_name or "unknown"
        if key not in seen:
            seen.add(key)
            latest.append(training_to_dict(row))
    return latest


def get_dashboard_statistics(db: Session) -> Dict[str, Any]:
    total_predictions = int(db.query(func.count(MLPrediction.id)).scalar() or 0)
    benign_count = int(
        db.query(func.count(MLPrediction.id)).filter(MLPrediction.final_classification == "BENIGN").scalar() or 0
    )
    suspicious_count = int(
        db.query(func.count(MLPrediction.id)).filter(MLPrediction.final_classification == "SUSPICIOUS").scalar() or 0
    )
    dangerous_count = int(
        db.query(func.count(MLPrediction.id)).filter(MLPrediction.final_classification == "DANGEROUS").scalar() or 0
    )
    anomalies_count = int(
        db.query(func.count(MLPrediction.id)).filter(MLPrediction.is_anomaly.is_(True)).scalar() or 0
    )
    failed_logins = int(
        db.query(func.count(AuthenticationEvent.id))
        .filter(AuthenticationEvent.auth_status.in_(["FAILED", "LOCKOUT"]))
        .scalar()
        or 0
    )
    successful_logins = int(
        db.query(func.count(AuthenticationEvent.id))
        .filter(AuthenticationEvent.auth_status == "SUCCESS")
        .scalar()
        or 0
    )
    total_alerts = int(db.query(func.count(SecurityAlert.id)).scalar() or 0)
    open_alerts = int(
        db.query(func.count(SecurityAlert.id)).filter(SecurityAlert.status.in_(["OPEN", "INVESTIGATING"])).scalar() or 0
    )
    avg_threat_score = float(db.query(func.avg(MLPrediction.threat_score)).scalar() or 0.0)
    avg_latency_ms = float(db.query(func.avg(MLPrediction.inference_latency_ms)).scalar() or 0.0)

    total_system = int(db.query(func.count(SystemEvent.id)).scalar() or 0)
    total_apps = int(db.query(func.count(ApplicationEvent.id)).scalar() or 0)
    total_auth = int(db.query(func.count(AuthenticationEvent.id)).scalar() or 0)
    total_network = int(db.query(func.count(NetworkEvent.id)).scalar() or 0)

    # Chart 1 & 2: Threat classification breakdown
    classification_breakdown = [
        {"name": "BENIGN", "count": benign_count},
        {"name": "SUSPICIOUS", "count": suspicious_count},
        {"name": "DANGEROUS", "count": dangerous_count},
    ]

    # Chart 3: Model performance comparison (latest run per model)
    latest_models = get_latest_training_results(db)
    model_comparison = []
    for m in latest_models:
        if m.get("status") == "TRAINED" and m.get("accuracy") is not None:
            model_comparison.append(
                {
                    "model_name": m["model_name"],
                    "accuracy": round((m["accuracy"] or 0) * 100, 2),
                    "precision": round((m["precision_score"] or 0) * 100, 2),
                    "recall": round((m["recall_score"] or 0) * 100, 2),
                    "f1_score": round((m["f1_score"] or 0) * 100, 2),
                }
            )

    # Chart 4: Login failure timeline (grouped by date)
    failed_auth_rows = (
        db.query(AuthenticationEvent.timestamp, AuthenticationEvent.auth_status)
        .order_by(asc(AuthenticationEvent.timestamp))
        .all()
    )
    login_by_date: Dict[str, Dict[str, Any]] = {}
    for ts, auth_status in failed_auth_rows:
        if ts is None:
            continue
        day = ts.strftime("%Y-%m-%d")
        bucket = login_by_date.setdefault(day, {"date": day, "failed": 0, "success": 0})
        if (auth_status or "").upper() in ("FAILED", "LOCKOUT"):
            bucket["failed"] += 1
        elif (auth_status or "").upper() == "SUCCESS":
            bucket["success"] += 1
    login_timeline = list(login_by_date.values())

    # Chart 5: Daily security event trend
    pred_rows = (
        db.query(MLPrediction.timestamp, MLPrediction.final_classification, MLPrediction.threat_score)
        .order_by(asc(MLPrediction.timestamp))
        .all()
    )
    daily_trend_map: Dict[str, Dict[str, Any]] = {}
    score_bins = [
        {"range": "0-20", "count": 0},
        {"range": "21-40", "count": 0},
        {"range": "41-60", "count": 0},
        {"range": "61-80", "count": 0},
        {"range": "81-100", "count": 0},
    ]
    for ts, cls_name, score in pred_rows:
        if ts is not None:
            day = ts.strftime("%Y-%m-%d")
            bucket = daily_trend_map.setdefault(
                day, {"date": day, "benign": 0, "suspicious": 0, "dangerous": 0, "total": 0}
            )
            bucket["total"] += 1
            if cls_name == "BENIGN":
                bucket["benign"] += 1
            elif cls_name == "SUSPICIOUS":
                bucket["suspicious"] += 1
            elif cls_name == "DANGEROUS":
                bucket["dangerous"] += 1

        if score is not None:
            s = float(score)
            if s <= 20:
                score_bins[0]["count"] += 1
            elif s <= 40:
                score_bins[1]["count"] += 1
            elif s <= 60:
                score_bins[2]["count"] += 1
            elif s <= 80:
                score_bins[3]["count"] += 1
            else:
                score_bins[4]["count"] += 1

    # Category counts
    cat_rows = (
        db.query(MLPrediction.event_category, func.count(MLPrediction.id))
        .group_by(MLPrediction.event_category)
        .all()
    )
    category_counts = {cat: int(cnt) for cat, cnt in cat_rows}

    deep_path_count = int(
        db.query(func.count(MLPrediction.id)).filter(MLPrediction.path_used == "DEEP").scalar() or 0
    )
    fast_path_count = total_predictions - deep_path_count

    return {
        "summary": {
            "total_events_analyzed": total_predictions,
            "total_benign": benign_count,
            "total_suspicious": suspicious_count,
            "total_dangerous": dangerous_count,
            "failed_login_attempts": failed_logins,
            "successful_logins": successful_logins,
            "detected_anomalies": anomalies_count,
            "total_alerts": total_alerts,
            "open_alerts": open_alerts,
            "avg_threat_score": round(avg_threat_score, 2),
            "avg_latency_ms": round(avg_latency_ms, 2),
            "fast_path_count": fast_path_count,
            "deep_path_count": deep_path_count,
            "total_raw_events": total_system + total_apps + total_auth + total_network,
            "system_events": total_system,
            "application_events": total_apps,
            "authentication_events": total_auth,
            "network_events": total_network,
        },
        "charts": {
            "classification_breakdown": classification_breakdown,
            "model_comparison": model_comparison,
            "login_timeline": login_timeline,
            "daily_trend": list(daily_trend_map.values()),
            "threat_score_distribution": score_bins,
        },
        "category_counts": category_counts,
        "latest_models": latest_models,
    }


def get_database_info(db: Session, db_path: str) -> Dict[str, Any]:
    # Ping DB
    connected = False
    try:
        db.execute(text("SELECT 1"))
        connected = True
    except Exception:
        connected = False

    table_models = [
        ("system_events", SystemEvent),
        ("application_events", ApplicationEvent),
        ("authentication_events", AuthenticationEvent),
        ("network_events", NetworkEvent),
        ("ml_predictions", MLPrediction),
        ("security_alerts", SecurityAlert),
        ("model_training_results", ModelTrainingResult),
        ("analyst_feedback", AnalystFeedback),
        ("incident_reports", IncidentReport),
        ("response_actions", ResponseAction),
    ]
    table_counts: Dict[str, int] = {}
    last_ts: Optional[datetime] = None
    for tname, model_cls in table_models:
        cnt = int(db.query(func.count(model_cls.id)).scalar() or 0)
        table_counts[tname] = cnt
        if cnt > 0:
            latest = db.query(func.max(model_cls.timestamp)).scalar()
            if latest is not None:
                latest_utc = latest if latest.tzinfo else latest.replace(tzinfo=timezone.utc)
                if last_ts is None or latest_utc > last_ts:
                    last_ts = latest_utc

    total_events = (
        table_counts["system_events"]
        + table_counts["application_events"]
        + table_counts["authentication_events"]
        + table_counts["network_events"]
    )
    training_history = [
        training_to_dict(r)
        for r in db.query(ModelTrainingResult)
        .order_by(desc(ModelTrainingResult.timestamp), desc(ModelTrainingResult.id))
        .limit(20)
        .all()
    ]

    return {
        "connection_status": "CONNECTED" if connected else "DISCONNECTED",
        "database_type": "SQLite (SQLAlchemy ORM)",
        "database_file": "database/logzero.db",
        "table_counts": table_counts,
        "total_stored_events": total_events,
        "total_ml_predictions": table_counts["ml_predictions"],
        "total_security_alerts": table_counts["security_alerts"],
        "last_database_update": serialize_dt(last_ts),
        "training_history": training_history,
    }


def export_table_to_csv(rows: List[Dict[str, Any]], fieldnames: List[str]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        sanitized = {k: _sanitize_csv_cell(row.get(k)) for k in fieldnames}
        writer.writerow(sanitized)
    return output.getvalue()
