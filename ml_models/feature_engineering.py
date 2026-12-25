"""
Shared Feature Engineering Pipeline for LogZero ML Models.

Used identically by:
- ml_models/dataset_generator.py
- train_models.py
- verify_models.py
- backend/app/services/ml_inference.py
"""
import math
import ipaddress
from datetime import datetime, timezone
from typing import Dict, Any, List

FEATURE_NAMES: List[str] = [
    "event_category_code",
    "hour_of_day",
    "cpu_percent",
    "memory_percent",
    "is_privileged",
    "auth_failed_flag",
    "auth_failure_count_window",
    "suspicious_keyword_count",
    "suspicious_process_flag",
    "benign_app_flag",
    "dst_port_risk",
    "external_ip_flag",
    "network_connection_flag",
    "command_line_length",
    "entropy_score",
    "action_risk_code",
]

CLASS_LABELS: List[str] = ["BENIGN", "SUSPICIOUS", "DANGEROUS"]
LABEL_TO_ID: Dict[str, int] = {"BENIGN": 0, "SUSPICIOUS": 1, "DANGEROUS": 2}
ID_TO_LABEL: Dict[int, str] = {0: "BENIGN", 1: "SUSPICIOUS", 2: "DANGEROUS"}

CATEGORY_CODES: Dict[str, float] = {
    "application": 0.0,
    "system": 1.0,
    "network": 2.0,
    "authentication": 3.0,
}

SUSPICIOUS_KEYWORDS = [
    "failed password",
    "authentication failure",
    "invalid user",
    "login failed",
    "brute force",
    "bruteforce",
    "multiple failed",
    "account lockout",
    "unauthorized",
    "access denied",
    "permission denied",
    "mimikatz",
    "vssadmin",
    "delete shadows",
    "ransom",
    ".locked",
    "encrypting files",
    "/etc/shadow",
    "psexec",
    "wmic process",
    "reverse shell",
    "nc -e",
    "bash -i",
    "powershell -enc",
    "encodedcommand",
    "base64 -d",
    "chmod 777",
    "curl | sh",
    "wget | bash",
    "disable firewall",
    "sqlmap",
    "nmap",
    "exfiltrat",
    "port scan",
    "lateral movement",
    "privilege escalation",
    "uid 0",
    "meterpreter",
    "cryptominer",
    "xmrig",
    "keylogger",
    "rootkit",
]

SUSPICIOUS_PROCESSES = {
    "nc", "ncat", "netcat", "nmap", "hydra", "mimikatz", "psexec", "sqlmap",
    "xmrig", "msfconsole", "meterpreter", "john", "hashcat", "masscan",
    "socat", "bloodhound", "rubeus", "cobaltstrike", "nikto", "gobuster",
}

BENIGN_APPS = {
    "safari", "google chrome", "chrome", "firefox", "edge", "brave",
    "code", "visual studio code", "vscode", "cursor", "finder", "notes",
    "notepad", "notepad.exe", "textedit", "preview", "slack", "zoom",
    "teams", "spotify", "mail", "calendar", "messages", "facetime",
    "system settings", "system preferences", "activity monitor",
    "terminal", "iterm2", "windowserver", "dock", "spotlight",
    "calculator", "music", "photos", "pages", "numbers", "keynote",
    "excel", "word", "powerpoint", "explorer.exe", "svchost.exe",
    "python", "python3", "node", "uvicorn", "docker", "postgres", "sqlite",
}

HIGH_RISK_PORTS = {4444, 5555, 6667, 1337, 31337, 9001, 12345, 54321, 8888, 6666}
ADMIN_PORTS = {22, 23, 135, 139, 445, 1433, 3306, 3389, 5432, 5900, 5985, 5986}
STANDARD_PORTS = {80, 443, 53, 123, 993, 995, 587, 8080, 8443}


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    sample = text[:512]
    counts: Dict[str, int] = {}
    for ch in sample:
        counts[ch] = counts.get(ch, 0) + 1
    length = float(len(sample))
    entropy = 0.0
    for c in counts.values():
        p = c / length
        entropy -= p * math.log2(p)
    return round(min(entropy, 8.0), 4)


def is_external_ip(ip_str: Any) -> float:
    if not ip_str:
        return 0.0
    s = str(ip_str).strip()
    if s in ("", "localhost", "::1", "127.0.0.1", "0.0.0.0", "*"):
        return 0.0
    try:
        addr = ipaddress.ip_address(s)
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast:
            return 0.0
        return 1.0
    except ValueError:
        return 0.0


def compute_port_risk(dst_port: Any) -> float:
    if dst_port is None:
        return 0.0
    try:
        port = int(dst_port)
    except (ValueError, TypeError):
        return 0.0
    if port <= 0:
        return 0.0
    if port in HIGH_RISK_PORTS:
        return 1.0
    if port in ADMIN_PORTS:
        return 0.7
    if port in STANDARD_PORTS:
        return 0.2
    if port > 49151:
        return 0.35
    return 0.25


def extract_features(event: Dict[str, Any]) -> Dict[str, float]:
    """Convert an event dictionary into the standardized 16-feature vector dict."""
    category = str(event.get("event_category", "system")).lower().strip()
    cat_code = CATEGORY_CODES.get(category, 1.0)

    ts = event.get("timestamp")
    if isinstance(ts, datetime):
        hour = float(ts.hour)
    elif isinstance(ts, str) and ts:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            hour = float(dt.hour)
        except ValueError:
            hour = float(datetime.now(timezone.utc).hour)
    else:
        hour = float(datetime.now(timezone.utc).hour)

    cpu = float(event.get("cpu_percent") or 0.0)
    cpu = max(0.0, min(100.0, cpu))

    mem = float(event.get("memory_percent") or 0.0)
    if mem == 0.0 and event.get("memory_mb"):
        # Approximate relative to a 16GB laptop if only MB provided
        mem = min(100.0, (float(event["memory_mb"]) / 16384.0) * 100.0)
    mem = max(0.0, min(100.0, mem))

    description = str(event.get("description") or event.get("message") or "")
    command_line = str(event.get("command_line") or "")
    raw_log = str(event.get("raw_log") or "")
    app_name = str(event.get("application_name") or "").strip().lower()
    event_type = str(event.get("event_type") or "").lower()
    action = str(event.get("action") or "").lower()
    auth_status = str(event.get("auth_status") or "").upper()

    combined_text = f"{event_type} {action} {app_name} {description} {command_line} {raw_log}".lower()

    username = str(event.get("username") or event.get("user") or "").lower()
    is_priv = 1.0 if (
        bool(event.get("is_privileged"))
        or "sudo " in combined_text
        or "uid 0" in combined_text
        or "privilege escalation" in combined_text
        or (username == "root" and category == "authentication" and auth_status == "FAILED")
    ) else 0.0

    auth_failed = 1.0 if (
        auth_status in ("FAILED", "LOCKOUT", "DENIED")
        or "failed password" in combined_text
        or "invalid user" in combined_text
        or "authentication failure" in combined_text
        or "login failed" in combined_text
        or "multiple failed login" in combined_text
    ) else 0.0

    fail_count = float(event.get("failure_count_window") or 0.0)
    if auth_failed and fail_count == 0.0:
        fail_count = 4.0 if "multiple failed" in combined_text else 1.0
    fail_count = max(0.0, min(50.0, fail_count))

    kw_count = float(sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in combined_text))
    kw_count = min(8.0, kw_count)

    app_base = app_name.split("/")[-1].strip()
    susp_proc = 1.0 if (
        app_base in SUSPICIOUS_PROCESSES
        or any(proc in app_base for proc in ("mimikatz", "psexec", "xmrig", "sqlmap", "meterpreter", "hydra", "nmap", "hashcat", "netcat"))
    ) else 0.0

    benign_app = 1.0 if (
        app_base in BENIGN_APPS
        or any(b in app_base for b in ("chrome", "safari", "firefox", "visual studio", "notepad", "notes", "textedit", "finder", "slack", "zoom", "spotify", "preview", "calculator", "terminal", "code helper", "apple", "core", "windowserver"))
    ) and susp_proc == 0.0 else 0.0

    dst_port_risk = compute_port_risk(event.get("dst_port"))
    ext_ip = is_external_ip(event.get("dst_ip") or event.get("src_ip"))
    net_flag = 1.0 if (category == "network" or event.get("dst_port") or event.get("dst_ip")) else 0.0

    cmd_len = float(min(500, len(command_line) if command_line else len(description)))
    entropy = shannon_entropy(command_line if command_line else description)

    if auth_failed or any(tok in combined_text for tok in ("encrypt", "shadow", "delete", "ransom", "exploit", "denied", "lockout", "reverse shell")):
        action_risk = 2.0
    elif is_priv or "sudo" in action or "outbound" in str(event.get("direction", "")).lower() and dst_port_risk >= 0.7:
        action_risk = 1.0
    elif category == "network" and ext_ip > 0 and dst_port_risk >= 0.7:
        action_risk = 1.0
    else:
        action_risk = 0.0

    return {
        "event_category_code": cat_code,
        "hour_of_day": hour,
        "cpu_percent": round(cpu, 3),
        "memory_percent": round(mem, 3),
        "is_privileged": is_priv,
        "auth_failed_flag": auth_failed,
        "auth_failure_count_window": fail_count,
        "suspicious_keyword_count": kw_count,
        "suspicious_process_flag": susp_proc,
        "benign_app_flag": benign_app,
        "dst_port_risk": dst_port_risk,
        "external_ip_flag": ext_ip,
        "network_connection_flag": net_flag,
        "command_line_length": cmd_len,
        "entropy_score": entropy,
        "action_risk_code": action_risk,
    }


def features_dict_to_vector(feat_dict: Dict[str, float]) -> List[float]:
    return [float(feat_dict.get(name, 0.0)) for name in FEATURE_NAMES]
