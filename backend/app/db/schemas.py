from datetime import datetime
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, ConfigDict, Field


class EventIngestRequest(BaseModel):
    timestamp: Optional[datetime] = None
    event_category: str = Field(
        default="system",
        description="One of: system, application, authentication, network",
    )
    event_type: str = Field(default="SYSTEM_EVENT")
    description: str = Field(..., min_length=1)
    source: str = Field(default="laptop_agent")
    hostname: Optional[str] = None
    os_name: Optional[str] = None
    severity: Optional[str] = "INFO"

    # Application fields
    application_name: Optional[str] = None
    process_id: Optional[int] = None
    parent_pid: Optional[int] = None
    username: Optional[str] = None
    command_line: Optional[str] = None
    executable_path: Optional[str] = None
    action: Optional[str] = "PROCESS_OBSERVED"
    cpu_percent: Optional[float] = None
    memory_percent: Optional[float] = None
    memory_mb: Optional[float] = None
    disk_percent: Optional[float] = None
    is_privileged: Optional[bool] = False

    # Authentication fields
    auth_status: Optional[str] = None  # SUCCESS, FAILED, SUDO, LOCKOUT
    auth_method: Optional[str] = None
    failure_count_window: Optional[int] = 0

    # Network fields
    protocol: Optional[str] = None
    src_ip: Optional[str] = None
    src_port: Optional[int] = None
    dst_ip: Optional[str] = None
    dst_host: Optional[str] = None
    dst_port: Optional[int] = None
    connection_status: Optional[str] = None
    direction: Optional[str] = "OUTBOUND"
    bytes_sent: Optional[float] = None
    bytes_recv: Optional[float] = None

    raw_log: Optional[str] = None
    extra_metadata: Optional[Dict[str, Any]] = None


class AlertUpdateRequest(BaseModel):
    status: Optional[str] = None  # OPEN, INVESTIGATING, RESOLVED, FALSE_POSITIVE
    assigned_to: Optional[str] = None
    investigation_notes: Optional[str] = None
    severity: Optional[str] = None


class AnalystFeedbackCreate(BaseModel):
    alert_id: Optional[int] = None
    prediction_id: Optional[int] = None
    analyst_name: str = "SOC Analyst"
    verdict: str  # TRUE_POSITIVE, FALSE_POSITIVE, BENIGN_OVERRIDE, NEEDS_REVIEW
    corrected_label: Optional[str] = None
    comments: Optional[str] = None


class IncidentReportCreate(BaseModel):
    alert_id: Optional[int] = None
    title: str
    description: str
    severity: str = "MEDIUM"
    investigator: Optional[str] = "SOC Analyst"
    root_cause: Optional[str] = None
    remediation_summary: Optional[str] = None


class IncidentReportUpdate(BaseModel):
    status: Optional[str] = None
    investigator: Optional[str] = None
    root_cause: Optional[str] = None
    remediation_summary: Optional[str] = None


class MLPredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    timestamp: datetime
    event_type: str
    event_category: str
    description: str
    source: str
    application_name: Optional[str] = None
    username: Optional[str] = None
    src_ip: Optional[str] = None
    linked_table: Optional[str] = None
    linked_event_id: Optional[int] = None
    isolation_forest_result: Optional[str] = None
    isolation_forest_score: Optional[float] = None
    isolation_forest_risk: Optional[float] = None
    is_anomaly: bool = False
    xgboost_prediction: Optional[str] = None
    xgboost_confidence: Optional[float] = None
    xgboost_probabilities: Optional[Dict[str, float]] = None
    final_classification: str
    prediction_result: Optional[str] = None
    threat_score: Optional[float] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    inference_latency_ms: Optional[float] = None
    parsed_template: Optional[str] = None
    explanation: Optional[str] = None
    ae_error: Optional[float] = None
    ae_is_anomaly: Optional[bool] = False
    ae_risk: Optional[float] = None
    seq_probs: Optional[Dict[str, float]] = None
    transformer_probs: Optional[Dict[str, float]] = None
    gnn_score: Optional[float] = None
    campaign_id: Optional[str] = None
    correlated_entities: Optional[List[str]] = None
    path_used: Optional[str] = None


class SecurityAlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    timestamp: datetime
    event_type: str
    description: str
    source: str
    prediction_id: Optional[int] = None
    severity: str
    status: str
    title: str
    application_name: Optional[str] = None
    src_ip: Optional[str] = None
    username: Optional[str] = None
    threat_score: Optional[float] = None
    prediction_result: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    assigned_to: Optional[str] = None
    investigation_notes: Optional[str] = None
    updated_at: Optional[datetime] = None


class ModelTrainingResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    timestamp: datetime
    event_type: str
    description: str
    source: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    status: str
    dataset_name: str
    is_synthetic_dataset: bool
    dataset_disclaimer: Optional[str] = None
    training_samples: int
    testing_samples: int
    feature_count: int
    accuracy: Optional[float] = None
    precision_score: Optional[float] = None
    recall_score: Optional[float] = None
    f1_score: Optional[float] = None
    roc_auc: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: Optional[List[str]] = None
    per_class_metrics: Optional[Dict[str, Any]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    model_file_path: Optional[str] = None
    training_duration_sec: Optional[float] = None
    error_message: Optional[str] = None


class LegacyLogEvent(BaseModel):
    timestamp: Optional[str] = None
    source: str = "simulator"
    src_ip: Optional[str] = "192.168.1.100"
    dst_host: Optional[str] = "HOST-LOCAL"
    user: Optional[str] = "user"
    message: str
    application_name: Optional[str] = None
