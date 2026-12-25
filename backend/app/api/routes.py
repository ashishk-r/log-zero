import hmac
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.core.config import (
    ADMIN_EXPORT_TOKEN,
    DATABASE_PATH,
    GNN_MAX_EVENTS,
    GNN_WINDOW_MINUTES,
    SEQUENCE_LENGTH,
)
from app.db.crud import (
    alert_to_dict,
    count_recent_auth_failures,
    create_alert_if_needed,
    create_category_event,
    create_feedback,
    create_incident,
    create_prediction_record,
    export_table_to_csv,
    fetch_recent_graph_window,
    fetch_recent_sequence_events,
    get_correlated_campaigns,
    get_dashboard_statistics,
    get_database_info,
    get_latest_training_results,
    prediction_to_dict,
    query_predictions,
    serialize_dt,
    training_to_dict,
    update_alert,
    update_incident,
)
from app.db.database import get_db
from app.db.models import (
    AnalystFeedback,
    ApplicationEvent,
    AuthenticationEvent,
    IncidentReport,
    MLPrediction,
    ModelTrainingResult,
    NetworkEvent,
    ResponseAction,
    SecurityAlert,
    SystemEvent,
)
from app.db.schemas import (
    AlertUpdateRequest,
    AnalystFeedbackCreate,
    EventIngestRequest,
    IncidentReportCreate,
    IncidentReportUpdate,
    LegacyLogEvent,
)
from app.services.ml_inference import get_ml_service
from app.services.ws_manager import ws_manager

router = APIRouter()

import os
import re

_preprocessor = None
_enable_drain3 = os.getenv("LOGZERO_ENABLE_DRAIN3", "0") == "1"


def get_preprocessor():
    global _preprocessor
    if not _enable_drain3:
        return None
    if _preprocessor is None:
        try:
            from app.services.preprocessing import LogPreprocessor
            _preprocessor = LogPreprocessor()
        except Exception:
            _preprocessor = False
    return _preprocessor if _preprocessor else None


def fast_template(text: str) -> str:
    """Sub-millisecond log template normalization (IPs, hex hashes, standalone numbers)."""
    t = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", text)
    t = re.sub(r"\b0x[0-9a-fA-F]+\b", "<HEX>", t)
    t = re.sub(r"\b\d+\b", "<NUM>", t)
    return t


def verify_export_access(x_admin_token: Optional[str] = Header(default=None)):
    """Optional token guard for CSV exports when LOGZERO_ADMIN_TOKEN is configured."""
    if ADMIN_EXPORT_TOKEN:
        if not x_admin_token or not hmac.compare_digest(x_admin_token, ADMIN_EXPORT_TOKEN):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token header")


def _process_and_store_event(db: Session, payload: EventIngestRequest) -> Dict[str, Any]:
    # 1. Fast log template extraction (or full Drain3 if LOGZERO_ENABLE_DRAIN3=1)
    prep = get_preprocessor()
    parsed_template = fast_template(payload.raw_log or payload.description)
    if prep:
        try:
            parsed = prep.process_log(payload.raw_log or payload.description)
            parsed_template = parsed.get("template", parsed_template)
        except Exception:
            pass

    # 2. Enrich auth events with real DB failure window count
    category = (payload.event_category or "system").lower()
    if category == "authentication" and (payload.auth_status or "").upper() in ("FAILED", "LOCKOUT"):
        recent_failures = count_recent_auth_failures(
            db, username=payload.username, src_ip=payload.src_ip, window_minutes=10
        )
        if not payload.failure_count_window or payload.failure_count_window < recent_failures + 1:
            payload.failure_count_window = recent_failures + 1

    # 3. Fetch SQLite context for sequence (BiLSTM-GRU / Transformer) and graph (GAT GNN)
    seq_events = fetch_recent_sequence_events(
        db, username=payload.username, src_ip=payload.src_ip, limit=max(1, SEQUENCE_LENGTH - 1)
    )
    graph_events = fetch_recent_graph_window(
        db, window_minutes=GNN_WINDOW_MINUTES, limit=GNN_MAX_EVENTS
    )

    # 4. Run 6-model dynamic inference pipeline
    ml_service = get_ml_service()
    event_dict = payload.model_dump()
    inference = ml_service.predict(
        event_dict,
        sequence_events=seq_events,
        graph_events=graph_events,
    )

    # 5. Store raw event in its dedicated category table
    linked_table, raw_rec = create_category_event(
        db=db,
        payload=payload,
        threat_score=inference["threat_score"],
        prediction_result=inference["final_classification"],
        model_name=inference["model_name"],
        model_version=inference["model_version"],
        parsed_template=parsed_template,
    )

    # 6. Store prediction in ml_predictions
    pred_rec = create_prediction_record(
        db=db,
        payload=payload,
        linked_table=linked_table,
        linked_event_id=raw_rec.id,
        inference_out=inference,
        parsed_template=parsed_template,
    )

    # 7. Create security alert & advisory response action if SUSPICIOUS or DANGEROUS
    alert_rec = create_alert_if_needed(db=db, pred=pred_rec, payload=payload)

    db.commit()
    db.refresh(pred_rec)
    soar_actions: List[Dict[str, Any]] = []
    if alert_rec:
        db.refresh(alert_rec)
        act_rows = (
            db.query(ResponseAction)
            .filter(ResponseAction.alert_id == alert_rec.id)
            .all()
        )
        soar_actions = [
            {
                "id": a.id,
                "action": a.action_type,
                "target": a.target,
                "execution_mode": a.execution_mode,
                "status": a.status,
                "details": a.details,
            }
            for a in act_rows
        ]

    is_threat = pred_rec.final_classification in ("SUSPICIOUS", "DANGEROUS")
    result = prediction_to_dict(pred_rec)
    result.update({
        "is_threat": is_threat,
        "confidence": inference.get("confidence", 0.0),
        "threat_type": pred_rec.final_classification,
        "parsed_template": parsed_template,
        "reconstruction_anomaly": inference.get("reconstruction_anomaly"),
        "gnn_correlation": inference.get("gnn_correlation"),
        "soar_actions": soar_actions,
        "explainable_ai": inference.get("explainable_ai"),
        "alert": alert_to_dict(alert_rec) if alert_rec else None,
        "model_status": ml_service.get_status(),
    })
    return result


@router.get("/status")
def get_status(db: Session = Depends(get_db)):
    ml_service = get_ml_service()
    model_status = ml_service.get_status()
    db_info = get_database_info(db, str(DATABASE_PATH))
    latest_training = get_latest_training_results(db)

    return {
        "status": "operational",
        "system": "LogZero AI Threat Detection & Monitoring Platform v3.0",
        "database": {
            "status": db_info["connection_status"],
            "type": db_info["database_type"],
            "file": db_info["database_file"],
            "total_stored_events": db_info["total_stored_events"],
            "total_ml_predictions": db_info["total_ml_predictions"],
            "total_security_alerts": db_info["total_security_alerts"],
        },
        "models": model_status,
        "training_results_count": len(latest_training),
        "websocket_clients": ws_manager.connection_count(),
    }


@router.post("/events/ingest")
async def ingest_event(payload: EventIngestRequest, db: Session = Depends(get_db)):
    result = _process_and_store_event(db, payload)
    await ws_manager.broadcast_json({
        "type": "new_event",
        "data": result,
    })
    return result


@router.post("/analyze")
async def analyze_log_legacy(event: LegacyLogEvent, db: Session = Depends(get_db)):
    """Analyze endpoint routed through the full 6-model dynamic pipeline + SQLite + WebSocket."""
    msg_lower = event.message.lower()
    if any(k in msg_lower for k in ("password", "login", "ssh", "auth", "sudo", "uid 0")):
        category = "authentication"
        auth_status = "FAILED" if any(k in msg_lower for k in ("failed", "invalid", "denied")) else "SUCCESS"
        event_type = "FAILED_LOGIN" if auth_status == "FAILED" else "AUTH_EVENT"
    elif any(k in msg_lower for k in ("psexec", "wmic", "port", "connection", "tcp", "udp", "http", "smb")):
        category = "network"
        auth_status = None
        event_type = "NETWORK_EVENT"
    elif event.application_name or any(k in msg_lower for k in ("process", "started", "notepad", "chrome", "exec", "vssadmin")):
        category = "application"
        auth_status = None
        event_type = "PROCESS_ACTIVITY"
    else:
        category = "system"
        auth_status = None
        event_type = "SYSTEM_LOG"

    ingest_req = EventIngestRequest(
        event_category=category,
        event_type=event_type,
        description=event.message,
        source=event.source or "simulator",
        src_ip=event.src_ip,
        dst_host=event.dst_host,
        username=event.user,
        application_name=event.application_name,
        auth_status=auth_status,
        raw_log=event.message,
    )
    result = _process_and_store_event(db, ingest_req)
    await ws_manager.broadcast_json({"type": "new_event", "data": result})
    return result


@router.get("/logs")
def get_all_logs(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    model: Optional[str] = None,
    category: Optional[str] = None,
    classification: Optional[str] = None,
    source: Optional[str] = None,
    search: Optional[str] = None,
    db: Session = Depends(get_db),
):
    return query_predictions(
        db=db,
        limit=limit,
        offset=offset,
        date_from=date_from,
        date_to=date_to,
        model_filter=model,
        category=category,
        classification=classification,
        source=source,
        search=search,
    )


@router.get("/logs/recent")
def get_recent_logs(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return query_predictions(db=db, limit=limit, offset=0)


@router.get("/predictions")
def get_ml_predictions(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    model: Optional[str] = None,
    category: Optional[str] = None,
    classification: Optional[str] = None,
    source: Optional[str] = None,
    search: Optional[str] = None,
    db: Session = Depends(get_db),
):
    return query_predictions(
        db=db,
        limit=limit,
        offset=offset,
        date_from=date_from,
        date_to=date_to,
        model_filter=model,
        category=category,
        classification=classification,
        source=source,
        search=search,
    )


@router.delete("/predictions/{prediction_id}")
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    rec = db.query(MLPrediction).filter(MLPrediction.id == prediction_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Prediction not found")
    db.delete(rec)
    db.commit()
    return {"deleted": True, "id": prediction_id}


@router.get("/alerts")
def get_security_alerts(
    limit: int = Query(default=100, ge=1, le=500),
    status: Optional[str] = None,
    severity: Optional[str] = None,
    db: Session = Depends(get_db),
):
    q = db.query(SecurityAlert)
    if status and status.lower() != "all":
        q = q.filter(SecurityAlert.status == status.upper())
    if severity and severity.lower() != "all":
        q = q.filter(SecurityAlert.severity == severity.upper())
    total = q.count()
    items = q.order_by(desc(SecurityAlert.timestamp), desc(SecurityAlert.id)).limit(limit).all()
    return {"total": total, "items": [alert_to_dict(a) for a in items]}


@router.patch("/alerts/{alert_id}")
async def patch_alert_status(alert_id: int, payload: AlertUpdateRequest, db: Session = Depends(get_db)):
    alert = update_alert(db, alert_id, payload)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    data = alert_to_dict(alert)
    await ws_manager.broadcast_json({"type": "alert_updated", "data": data})
    return data


@router.put("/alerts/{alert_id}")
async def put_alert_status(alert_id: int, payload: AlertUpdateRequest, db: Session = Depends(get_db)):
    return await patch_alert_status(alert_id, payload, db)


@router.delete("/alerts/{alert_id}")
def delete_alert(alert_id: int, db: Session = Depends(get_db)):
    alert = db.query(SecurityAlert).filter(SecurityAlert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    db.delete(alert)
    db.commit()
    return {"deleted": True, "id": alert_id}


@router.get("/logs/logins")
@router.get("/auth-events")
def get_login_history(
    limit: int = Query(default=100, ge=1, le=500),
    auth_status: Optional[str] = None,
    db: Session = Depends(get_db),
):
    q = db.query(AuthenticationEvent)
    if auth_status and auth_status.lower() != "all":
        q = q.filter(AuthenticationEvent.auth_status == auth_status.upper())
    total = q.count()
    rows = q.order_by(desc(AuthenticationEvent.timestamp), desc(AuthenticationEvent.id)).limit(limit).all()
    return {
        "total": total,
        "items": [
            {
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "event_type": r.event_type,
                "description": r.description,
                "source": r.source,
                "username": r.username,
                "auth_status": r.auth_status,
                "auth_method": r.auth_method,
                "src_ip": r.src_ip,
                "dst_host": r.dst_host,
                "failure_count_window": r.failure_count_window,
                "is_privileged": bool(r.is_privileged),
                "threat_score": r.threat_score,
                "prediction_result": r.prediction_result,
                "model_name": r.model_name,
                "model_version": r.model_version,
            }
            for r in rows
        ],
    }


@router.get("/logs/applications")
@router.get("/application-events")
def get_application_activity(
    limit: int = Query(default=100, ge=1, le=500),
    search: Optional[str] = None,
    db: Session = Depends(get_db),
):
    q = db.query(ApplicationEvent)
    if search:
        q = q.filter(ApplicationEvent.application_name.ilike(f"%{search}%"))
    total = q.count()
    rows = q.order_by(desc(ApplicationEvent.timestamp), desc(ApplicationEvent.id)).limit(limit).all()
    return {
        "total": total,
        "items": [
            {
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "event_type": r.event_type,
                "description": r.description,
                "source": r.source,
                "application_name": r.application_name,
                "process_id": r.process_id,
                "username": r.username,
                "action": r.action,
                "cpu_percent": r.cpu_percent,
                "memory_mb": r.memory_mb,
                "is_privileged": bool(r.is_privileged),
                "threat_score": r.threat_score,
                "prediction_result": r.prediction_result,
                "model_name": r.model_name,
                "model_version": r.model_version,
            }
            for r in rows
        ],
    }


@router.get("/network-events")
def get_network_events(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    total = db.query(NetworkEvent).count()
    rows = db.query(NetworkEvent).order_by(desc(NetworkEvent.timestamp), desc(NetworkEvent.id)).limit(limit).all()
    return {
        "total": total,
        "items": [
            {
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "event_type": r.event_type,
                "description": r.description,
                "source": r.source,
                "protocol": r.protocol,
                "src_ip": r.src_ip,
                "src_port": r.src_port,
                "dst_ip": r.dst_ip,
                "dst_port": r.dst_port,
                "connection_status": r.connection_status,
                "process_name": r.process_name,
                "direction": r.direction,
                "threat_score": r.threat_score,
                "prediction_result": r.prediction_result,
                "model_name": r.model_name,
                "model_version": r.model_version,
            }
            for r in rows
        ],
    }


@router.get("/system-events")
def get_system_events(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    total = db.query(SystemEvent).count()
    rows = db.query(SystemEvent).order_by(desc(SystemEvent.timestamp), desc(SystemEvent.id)).limit(limit).all()
    return {
        "total": total,
        "items": [
            {
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "event_type": r.event_type,
                "description": r.description,
                "source": r.source,
                "hostname": r.hostname,
                "os_name": r.os_name,
                "severity": r.severity,
                "cpu_percent": r.cpu_percent,
                "memory_percent": r.memory_percent,
                "disk_percent": r.disk_percent,
                "threat_score": r.threat_score,
                "prediction_result": r.prediction_result,
                "model_name": r.model_name,
                "model_version": r.model_version,
            }
            for r in rows
        ],
    }


@router.get("/models/training-results")
def get_model_training_results(db: Session = Depends(get_db)):
    rows = (
        db.query(ModelTrainingResult)
        .order_by(desc(ModelTrainingResult.timestamp), desc(ModelTrainingResult.id))
        .all()
    )
    return {
        "total": len(rows),
        "latest": get_latest_training_results(db),
        "history": [training_to_dict(r) for r in rows],
    }


@router.get("/models/status")
def get_models_status(db: Session = Depends(get_db)):
    ml_service = get_ml_service()
    live = ml_service.get_status()
    return {
        "models": live["models"],
        "model_version": live["model_version"],
        "fast_path_threshold": live["fast_path_threshold"],
        "weights_fast": live["weights_fast"],
        "weights_deep": live["weights_deep"],
        "live_models": live,
        "latest_training": get_latest_training_results(db),
    }


@router.get("/campaigns")
def list_campaigns(limit: int = Query(default=25, ge=1, le=100), db: Session = Depends(get_db)):
    items = get_correlated_campaigns(db, limit=limit)
    return {"total": len(items), "items": items}


@router.post("/models/reload")
def reload_models():
    ml_service = get_ml_service()
    return ml_service.load_models()


@router.get("/dashboard/stats")
def dashboard_stats(db: Session = Depends(get_db)):
    stats = get_dashboard_statistics(db)
    stats["live_model_status"] = get_ml_service().get_status()
    return stats


@router.get("/feedback")
def list_feedback(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.query(AnalystFeedback).order_by(desc(AnalystFeedback.timestamp)).limit(limit).all()
    return {
        "total": len(rows),
        "items": [
            {
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "alert_id": r.alert_id,
                "prediction_id": r.prediction_id,
                "analyst_name": r.analyst_name,
                "verdict": r.verdict,
                "corrected_label": r.corrected_label,
                "comments": r.comments,
            }
            for r in rows
        ],
    }


@router.post("/feedback")
def submit_feedback(payload: AnalystFeedbackCreate, db: Session = Depends(get_db)):
    rec = create_feedback(db, payload)
    return {
        "id": rec.id,
        "timestamp": serialize_dt(rec.timestamp),
        "alert_id": rec.alert_id,
        "verdict": rec.verdict,
        "corrected_label": rec.corrected_label,
        "comments": rec.comments,
    }


@router.get("/incidents")
def list_incidents(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.query(IncidentReport).order_by(desc(IncidentReport.timestamp)).limit(limit).all()
    return {
        "total": len(rows),
        "items": [
            {
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "incident_code": r.incident_code,
                "alert_id": r.alert_id,
                "title": r.title,
                "description": r.description,
                "severity": r.severity,
                "status": r.status,
                "investigator": r.investigator,
                "root_cause": r.root_cause,
                "remediation_summary": r.remediation_summary,
                "closed_at": serialize_dt(r.closed_at),
            }
            for r in rows
        ],
    }


@router.post("/incidents")
def add_incident(payload: IncidentReportCreate, db: Session = Depends(get_db)):
    rec = create_incident(db, payload)
    return {"id": rec.id, "incident_code": rec.incident_code, "status": rec.status, "title": rec.title}


@router.patch("/incidents/{incident_id}")
def edit_incident(incident_id: int, payload: IncidentReportUpdate, db: Session = Depends(get_db)):
    rec = update_incident(db, incident_id, payload)
    if not rec:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"id": rec.id, "incident_code": rec.incident_code, "status": rec.status}


@router.get("/response-actions")
@router.get("/soar/history")
def get_response_actions(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(ResponseAction).order_by(desc(ResponseAction.timestamp), desc(ResponseAction.id)).limit(limit).all()
    return {
        "total_actions": db.query(ResponseAction).count(),
        "actions": [
            {
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "alert_id": r.alert_id,
                "action": r.action_type,
                "target": r.target,
                "execution_mode": r.execution_mode,
                "status": r.status,
                "threat_score": r.threat_score,
                "prediction_result": r.prediction_result,
                "details": r.details,
            }
            for r in rows
        ],
    }


@router.get("/incidents/recent")
def get_recent_incidents_legacy(db: Session = Depends(get_db)):
    preds = query_predictions(db, limit=25)["items"]
    return {"incidents": preds}


@router.get("/database/info")
def database_info(db: Session = Depends(get_db)):
    return get_database_info(db, str(DATABASE_PATH))


# ---- CSV Export Endpoints (Protected if LOGZERO_ADMIN_TOKEN is set) ----

@router.get("/export/events", dependencies=[Depends(verify_export_access)])
def export_events_csv(db: Session = Depends(get_db)):
    rows: List[Dict[str, Any]] = []
    for tbl, model in [
        ("system_events", SystemEvent),
        ("application_events", ApplicationEvent),
        ("authentication_events", AuthenticationEvent),
        ("network_events", NetworkEvent),
    ]:
        for r in db.query(model).order_by(desc(model.timestamp)).all():
            rows.append({
                "table": tbl,
                "id": r.id,
                "timestamp": serialize_dt(r.timestamp),
                "event_type": r.event_type,
                "source": r.source,
                "description": r.description,
                "threat_score": r.threat_score,
                "prediction_result": r.prediction_result,
                "model_name": r.model_name,
                "model_version": r.model_version,
            })
    rows.sort(key=lambda x: x["timestamp"] or "", reverse=True)
    csv_text = export_table_to_csv(
        rows,
        ["table", "id", "timestamp", "event_type", "source", "description", "threat_score", "prediction_result", "model_name", "model_version"],
    )
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="logzero_events.csv"'},
    )


@router.get("/export/predictions", dependencies=[Depends(verify_export_access)])
def export_predictions_csv(db: Session = Depends(get_db)):
    rows = [
        prediction_to_dict(p)
        for p in db.query(MLPrediction).order_by(desc(MLPrediction.timestamp)).all()
    ]
    csv_text = export_table_to_csv(
        rows,
        [
            "id", "timestamp", "event_category", "event_type", "source",
            "application_name", "username", "src_ip",
            "isolation_forest_result", "isolation_forest_score", "isolation_forest_risk",
            "xgboost_prediction", "xgboost_confidence", "final_classification",
            "threat_score", "model_name", "model_version", "description",
        ],
    )
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="logzero_predictions.csv"'},
    )


@router.get("/export/alerts", dependencies=[Depends(verify_export_access)])
def export_alerts_csv(db: Session = Depends(get_db)):
    rows = [
        alert_to_dict(a)
        for a in db.query(SecurityAlert).order_by(desc(SecurityAlert.timestamp)).all()
    ]
    csv_text = export_table_to_csv(
        rows,
        [
            "id", "timestamp", "severity", "status", "title", "event_type",
            "source", "application_name", "username", "src_ip",
            "threat_score", "prediction_result", "assigned_to",
            "investigation_notes", "description",
        ],
    )
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="logzero_alerts.csv"'},
    )


@router.get("/export/training-results", dependencies=[Depends(verify_export_access)])
def export_training_results_csv(db: Session = Depends(get_db)):
    rows = [
        training_to_dict(t)
        for t in db.query(ModelTrainingResult).order_by(desc(ModelTrainingResult.timestamp)).all()
    ]
    csv_text = export_table_to_csv(
        rows,
        [
            "id", "timestamp", "model_name", "model_version", "status",
            "dataset_name", "is_synthetic_dataset", "training_samples", "testing_samples",
            "accuracy", "precision_score", "recall_score", "f1_score", "roc_auc",
            "training_duration_sec", "model_file_path",
        ],
    )
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="logzero_training_results.csv"'},
    )
