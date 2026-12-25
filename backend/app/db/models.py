from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Text,
    Boolean,
    DateTime,
    JSON,
    ForeignKey,
    Index,
)
from sqlalchemy.orm import relationship
from app.db.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class CommonRecordMixin:
    """Common metadata columns required across all LogZero database records."""
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    event_type = Column(String(100), index=True, nullable=False)
    description = Column(Text, nullable=False, default="")
    source = Column(String(100), index=True, nullable=False, default="system")
    threat_score = Column(Float, nullable=True, index=True)
    prediction_result = Column(String(32), nullable=True, index=True)
    model_name = Column(String(120), nullable=True)
    model_version = Column(String(40), nullable=True)


class SystemEvent(CommonRecordMixin, Base):
    __tablename__ = "system_events"

    hostname = Column(String(120), nullable=True)
    os_name = Column(String(64), nullable=True)
    severity = Column(String(32), default="INFO", index=True)
    cpu_percent = Column(Float, nullable=True)
    memory_percent = Column(Float, nullable=True)
    disk_percent = Column(Float, nullable=True)
    raw_log = Column(Text, nullable=True)
    parsed_template = Column(Text, nullable=True)
    extra_metadata = Column(JSON, nullable=True)


class ApplicationEvent(CommonRecordMixin, Base):
    __tablename__ = "application_events"

    application_name = Column(String(180), index=True, nullable=False)
    process_id = Column(Integer, nullable=True, index=True)
    parent_pid = Column(Integer, nullable=True)
    username = Column(String(120), nullable=True)
    command_line = Column(Text, nullable=True)
    executable_path = Column(Text, nullable=True)
    action = Column(String(64), default="PROCESS_OBSERVED")
    cpu_percent = Column(Float, nullable=True)
    memory_mb = Column(Float, nullable=True)
    is_privileged = Column(Boolean, default=False)
    raw_log = Column(Text, nullable=True)


class AuthenticationEvent(CommonRecordMixin, Base):
    __tablename__ = "authentication_events"

    username = Column(String(120), index=True, nullable=True)
    auth_status = Column(String(32), index=True, nullable=False)  # SUCCESS, FAILED, SUDO, LOCKOUT
    auth_method = Column(String(64), nullable=True)
    src_ip = Column(String(64), nullable=True, index=True)
    dst_host = Column(String(120), nullable=True)
    failure_count_window = Column(Integer, default=0)
    is_privileged = Column(Boolean, default=False)
    raw_log = Column(Text, nullable=True)


class NetworkEvent(CommonRecordMixin, Base):
    __tablename__ = "network_events"

    protocol = Column(String(24), nullable=True)
    src_ip = Column(String(64), nullable=True, index=True)
    src_port = Column(Integer, nullable=True)
    dst_ip = Column(String(64), nullable=True, index=True)
    dst_port = Column(Integer, nullable=True, index=True)
    connection_status = Column(String(48), nullable=True)
    process_name = Column(String(180), nullable=True)
    process_id = Column(Integer, nullable=True)
    direction = Column(String(24), default="OUTBOUND")
    bytes_sent = Column(Float, nullable=True)
    bytes_recv = Column(Float, nullable=True)
    raw_log = Column(Text, nullable=True)


class MLPrediction(CommonRecordMixin, Base):
    __tablename__ = "ml_predictions"

    event_category = Column(String(64), index=True, nullable=False)  # system, application, authentication, network
    linked_table = Column(String(64), nullable=True)
    linked_event_id = Column(Integer, nullable=True, index=True)
    application_name = Column(String(180), nullable=True, index=True)
    username = Column(String(120), nullable=True)
    src_ip = Column(String(64), nullable=True)

    # Model 1: Isolation Forest
    isolation_forest_result = Column(String(48), nullable=True)  # Normal, Anomaly Detected, NOT_TRAINED
    isolation_forest_score = Column(Float, nullable=True)  # Raw decision score
    isolation_forest_risk = Column(Float, nullable=True)  # Normalized 0..100
    is_anomaly = Column(Boolean, default=False, index=True)

    # Model 2: XGBoost Classifier
    xgboost_prediction = Column(String(32), nullable=True, index=True)  # BENIGN, SUSPICIOUS, DANGEROUS, NOT_TRAINED
    xgboost_confidence = Column(Float, nullable=True)
    xgboost_probabilities = Column(JSON, nullable=True)  # {"BENIGN": ..., "SUSPICIOUS": ..., "DANGEROUS": ...}

    # Aggregated result
    final_classification = Column(String(32), index=True, nullable=False)  # BENIGN, SUSPICIOUS, DANGEROUS
    inference_latency_ms = Column(Float, nullable=True)
    parsed_template = Column(Text, nullable=True)
    features_snapshot = Column(JSON, nullable=True)
    explanation = Column(Text, nullable=True)

    # Model 3: PyTorch Autoencoder
    ae_error = Column(Float, nullable=True)
    ae_is_anomaly = Column(Boolean, default=False)
    ae_risk = Column(Float, nullable=True)

    # Model 4 & 5: Sequence models (BiLSTM-GRU & Compact Transformer)
    seq_probs = Column(JSON, nullable=True)
    transformer_probs = Column(JSON, nullable=True)

    # Model 6: Pure-PyTorch 2-Layer GAT GNN correlation
    gnn_score = Column(Float, nullable=True)
    campaign_id = Column(String(64), nullable=True, index=True)
    correlated_entities = Column(JSON, nullable=True)

    # Dynamic model switching path ("FAST" or "DEEP")
    path_used = Column(String(32), nullable=True, index=True)

    alerts = relationship("SecurityAlert", back_populates="prediction")

    __table_args__ = (
        Index("ix_ml_pred_cat_class", "event_category", "final_classification"),
    )


class SecurityAlert(CommonRecordMixin, Base):
    __tablename__ = "security_alerts"

    prediction_id = Column(Integer, ForeignKey("ml_predictions.id", ondelete="SET NULL"), nullable=True)
    severity = Column(String(24), index=True, nullable=False)  # LOW, MEDIUM, HIGH, CRITICAL
    status = Column(String(32), index=True, default="OPEN")  # OPEN, INVESTIGATING, RESOLVED, FALSE_POSITIVE
    title = Column(String(220), nullable=False)
    application_name = Column(String(180), nullable=True)
    src_ip = Column(String(64), nullable=True)
    username = Column(String(120), nullable=True)
    assigned_to = Column(String(120), nullable=True)
    investigation_notes = Column(Text, nullable=True)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)

    prediction = relationship("MLPrediction", back_populates="alerts")
    feedback_entries = relationship("AnalystFeedback", back_populates="alert")
    incident_reports = relationship("IncidentReport", back_populates="alert")
    response_actions = relationship("ResponseAction", back_populates="alert")


class ModelTrainingResult(CommonRecordMixin, Base):
    __tablename__ = "model_training_results"

    status = Column(String(32), index=True, nullable=False)  # TRAINED, NOT TRAINED, ERROR
    dataset_name = Column(String(180), nullable=False)
    is_synthetic_dataset = Column(Boolean, default=True)
    dataset_disclaimer = Column(Text, nullable=True)
    training_samples = Column(Integer, default=0)
    testing_samples = Column(Integer, default=0)
    feature_count = Column(Integer, default=0)

    accuracy = Column(Float, nullable=True)
    precision_score = Column(Float, nullable=True)
    recall_score = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    roc_auc = Column(Float, nullable=True)
    confusion_matrix = Column(JSON, nullable=True)
    class_labels = Column(JSON, nullable=True)
    per_class_metrics = Column(JSON, nullable=True)
    hyperparameters = Column(JSON, nullable=True)
    model_file_path = Column(Text, nullable=True)
    training_duration_sec = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)


class AnalystFeedback(CommonRecordMixin, Base):
    __tablename__ = "analyst_feedback"

    alert_id = Column(Integer, ForeignKey("security_alerts.id", ondelete="SET NULL"), nullable=True)
    prediction_id = Column(Integer, ForeignKey("ml_predictions.id", ondelete="SET NULL"), nullable=True)
    analyst_name = Column(String(120), nullable=False, default="SOC Analyst")
    verdict = Column(String(48), nullable=False)  # TRUE_POSITIVE, FALSE_POSITIVE, BENIGN_OVERRIDE, NEEDS_REVIEW
    corrected_label = Column(String(32), nullable=True)
    comments = Column(Text, nullable=True)

    alert = relationship("SecurityAlert", back_populates="feedback_entries")


class IncidentReport(CommonRecordMixin, Base):
    __tablename__ = "incident_reports"

    alert_id = Column(Integer, ForeignKey("security_alerts.id", ondelete="SET NULL"), nullable=True)
    incident_code = Column(String(64), unique=True, index=True, nullable=False)
    title = Column(String(220), nullable=False)
    severity = Column(String(24), nullable=False, default="MEDIUM")
    status = Column(String(32), nullable=False, default="OPEN")  # OPEN, CONTAINED, CLOSED
    investigator = Column(String(120), nullable=True)
    root_cause = Column(Text, nullable=True)
    remediation_summary = Column(Text, nullable=True)
    closed_at = Column(DateTime(timezone=True), nullable=True)

    alert = relationship("SecurityAlert", back_populates="incident_reports")


class ResponseAction(CommonRecordMixin, Base):
    __tablename__ = "response_actions"

    alert_id = Column(Integer, ForeignKey("security_alerts.id", ondelete="SET NULL"), nullable=True)
    action_type = Column(String(80), nullable=False, index=True)  # LOG_ONLY, ALERT_ESCALATION, CREATE_SOC_TICKET, etc.
    target = Column(String(180), nullable=False)
    execution_mode = Column(String(32), default="ADVISORY_SIMULATED")  # Never kills real OS processes silently
    status = Column(String(48), nullable=False, default="RECORDED")
    details = Column(Text, nullable=True)

    alert = relationship("SecurityAlert", back_populates="response_actions")
