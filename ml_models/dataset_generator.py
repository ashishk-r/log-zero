"""
Generate a clearly labelled LOCAL SYNTHETIC dataset of controlled benign,
suspicious, and dangerous laptop/OS security scenarios.

IMPORTANT:
Synthetic evaluation results MUST NOT be presented as real-world
cybersecurity detection accuracy. This dataset exists to enable reproducible
local model training, verification, and pipeline testing when no public
dataset (e.g., BGL, HDFS, CIC-IDS, UNSW-NB15) is present locally.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from ml_models.feature_engineering import FEATURE_NAMES, LABEL_TO_ID

DATASET_NAME = "logzero_synthetic_dataset.csv"
DATASET_DISCLAIMER = (
    "Controlled synthetic dataset generated from simulated benign, suspicious, and dangerous "
    "endpoint scenarios. Evaluation metrics reflect separation on this local dataset and do NOT "
    "represent real-world cybersecurity performance."
)


def generate_synthetic_dataset(output_path: Path, seed: int = 42, n_samples: int = 3600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    n_benign = int(n_samples * 0.62)
    n_suspicious = int(n_samples * 0.22)
    n_dangerous = n_samples - n_benign - n_suspicious

    # 1. BENIGN scenarios: normal desktop apps, routine system events, normal logins, HTTPS traffic
    for _ in range(n_benign):
        scenario = rng.choice(["app", "system", "network", "auth_ok"], p=[0.45, 0.20, 0.20, 0.15])
        hour = float(rng.integers(7, 23))
        if rng.random() < 0.08:
            hour = float(rng.integers(0, 24))  # Occasional late-night legitimate work

        if scenario == "app":
            row = {
                "event_category_code": 0.0,
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(12, 10), 0.1, 65)),
                "memory_percent": float(np.clip(rng.normal(14, 9), 0.5, 55)),
                "is_privileged": float(rng.random() < 0.02),
                "auth_failed_flag": 0.0,
                "auth_failure_count_window": 0.0,
                "suspicious_keyword_count": 0.0,
                "suspicious_process_flag": 0.0,
                "benign_app_flag": float(rng.random() < 0.88),
                "dst_port_risk": 0.0,
                "external_ip_flag": 0.0,
                "network_connection_flag": 0.0,
                "command_line_length": float(np.clip(rng.normal(42, 22), 8, 180)),
                "entropy_score": float(np.clip(rng.normal(3.6, 0.4), 2.0, 4.9)),
                "action_risk_code": 0.0,
            }
        elif scenario == "system":
            row = {
                "event_category_code": 1.0,
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(24, 15), 1, 78)),
                "memory_percent": float(np.clip(rng.normal(45, 14), 10, 82)),
                "is_privileged": 0.0,
                "auth_failed_flag": 0.0,
                "auth_failure_count_window": 0.0,
                "suspicious_keyword_count": float(rng.random() < 0.03),
                "suspicious_process_flag": 0.0,
                "benign_app_flag": float(rng.random() < 0.5),
                "dst_port_risk": 0.0,
                "external_ip_flag": 0.0,
                "network_connection_flag": 0.0,
                "command_line_length": float(np.clip(rng.normal(58, 25), 12, 160)),
                "entropy_score": float(np.clip(rng.normal(3.8, 0.35), 2.5, 4.8)),
                "action_risk_code": 0.0,
            }
        elif scenario == "network":
            row = {
                "event_category_code": 2.0,
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(10, 7), 0.1, 40)),
                "memory_percent": float(np.clip(rng.normal(18, 10), 1, 50)),
                "is_privileged": 0.0,
                "auth_failed_flag": 0.0,
                "auth_failure_count_window": 0.0,
                "suspicious_keyword_count": 0.0,
                "suspicious_process_flag": 0.0,
                "benign_app_flag": float(rng.random() < 0.8),
                "dst_port_risk": float(rng.choice([0.0, 0.2, 0.25], p=[0.1, 0.75, 0.15])),
                "external_ip_flag": float(rng.random() < 0.65),
                "network_connection_flag": 1.0,
                "command_line_length": float(np.clip(rng.normal(55, 20), 15, 140)),
                "entropy_score": float(np.clip(rng.normal(3.7, 0.35), 2.5, 4.7)),
                "action_risk_code": 0.0,
            }
        else:  # auth_ok (occasional single typoed password treated as benign noise)
            typo = rng.random() < 0.06
            row = {
                "event_category_code": 3.0,
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(6, 4), 0.1, 25)),
                "memory_percent": float(np.clip(rng.normal(10, 5), 1, 35)),
                "is_privileged": 0.0,
                "auth_failed_flag": float(typo),
                "auth_failure_count_window": 1.0 if typo else 0.0,
                "suspicious_keyword_count": 1.0 if typo else 0.0,
                "suspicious_process_flag": 0.0,
                "benign_app_flag": 0.0,
                "dst_port_risk": 0.2 if not typo else 0.35,
                "external_ip_flag": 0.0,
                "network_connection_flag": 0.0,
                "command_line_length": float(np.clip(rng.normal(48, 18), 15, 120)),
                "entropy_score": float(np.clip(rng.normal(3.65, 0.3), 2.7, 4.6)),
                "action_risk_code": 1.0 if typo else 0.0,
            }
        row["label"] = "BENIGN"
        row["label_id"] = LABEL_TO_ID["BENIGN"]
        row["scenario"] = f"benign_{scenario}"
        rows.append(row)

    # 2. SUSPICIOUS scenarios: repeated failed logins, unusual sudo, port scanning, admin port outbound
    for _ in range(n_suspicious):
        scenario = rng.choice(["failed_auth", "unusual_sudo", "port_probe", "high_cpu_unknown"], p=[0.38, 0.24, 0.24, 0.14])
        hour = float(rng.choice(list(range(0, 6)) + list(range(22, 24)) + list(range(9, 18))))

        if scenario == "failed_auth":
            fail_cnt = float(rng.integers(2, 9))
            row = {
                "event_category_code": 3.0,
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(14, 8), 1, 50)),
                "memory_percent": float(np.clip(rng.normal(20, 10), 2, 55)),
                "is_privileged": float(rng.random() < 0.35),
                "auth_failed_flag": 1.0,
                "auth_failure_count_window": fail_cnt,
                "suspicious_keyword_count": float(rng.choice([1, 2], p=[0.6, 0.4])),
                "suspicious_process_flag": 0.0,
                "benign_app_flag": 0.0,
                "dst_port_risk": float(rng.choice([0.0, 0.7], p=[0.4, 0.6])),
                "external_ip_flag": float(rng.random() < 0.45),
                "network_connection_flag": float(rng.random() < 0.5),
                "command_line_length": float(np.clip(rng.normal(95, 35), 30, 260)),
                "entropy_score": float(np.clip(rng.normal(4.2, 0.45), 3.1, 5.4)),
                "action_risk_code": 2.0,
            }
        elif scenario == "unusual_sudo":
            row = {
                "event_category_code": float(rng.choice([0.0, 3.0])),
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(32, 16), 2, 85)),
                "memory_percent": float(np.clip(rng.normal(30, 12), 5, 70)),
                "is_privileged": 1.0,
                "auth_failed_flag": float(rng.random() < 0.25),
                "auth_failure_count_window": float(rng.integers(0, 3)),
                "suspicious_keyword_count": float(rng.choice([1, 2], p=[0.7, 0.3])),
                "suspicious_process_flag": float(rng.random() < 0.2),
                "benign_app_flag": float(rng.random() < 0.35),
                "dst_port_risk": float(rng.choice([0.0, 0.7], p=[0.65, 0.35])),
                "external_ip_flag": float(rng.random() < 0.2),
                "network_connection_flag": float(rng.random() < 0.3),
                "command_line_length": float(np.clip(rng.normal(135, 55), 35, 360)),
                "entropy_score": float(np.clip(rng.normal(4.4, 0.45), 3.3, 5.8)),
                "action_risk_code": 1.0,
            }
        elif scenario == "port_probe":
            row = {
                "event_category_code": 2.0,
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(28, 14), 2, 75)),
                "memory_percent": float(np.clip(rng.normal(24, 10), 4, 60)),
                "is_privileged": 0.0,
                "auth_failed_flag": 0.0,
                "auth_failure_count_window": 0.0,
                "suspicious_keyword_count": float(rng.choice([0, 1, 2], p=[0.3, 0.5, 0.2])),
                "suspicious_process_flag": float(rng.random() < 0.35),
                "benign_app_flag": 0.0,
                "dst_port_risk": float(rng.choice([0.7, 1.0], p=[0.75, 0.25])),
                "external_ip_flag": 1.0,
                "network_connection_flag": 1.0,
                "command_line_length": float(np.clip(rng.normal(110, 40), 25, 280)),
                "entropy_score": float(np.clip(rng.normal(4.3, 0.45), 3.2, 5.6)),
                "action_risk_code": 1.0,
            }
        else:
            row = {
                "event_category_code": float(rng.choice([0.0, 1.0])),
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(78, 12), 45, 99)),
                "memory_percent": float(np.clip(rng.normal(68, 14), 35, 96)),
                "is_privileged": float(rng.random() < 0.35),
                "auth_failed_flag": 0.0,
                "auth_failure_count_window": 0.0,
                "suspicious_keyword_count": float(rng.choice([0, 1], p=[0.55, 0.45])),
                "suspicious_process_flag": float(rng.random() < 0.25),
                "benign_app_flag": 0.0,
                "dst_port_risk": float(rng.choice([0.0, 0.35, 0.7], p=[0.5, 0.25, 0.25])),
                "external_ip_flag": float(rng.random() < 0.35),
                "network_connection_flag": float(rng.random() < 0.4),
                "command_line_length": float(np.clip(rng.normal(150, 60), 30, 380)),
                "entropy_score": float(np.clip(rng.normal(4.6, 0.5), 3.4, 6.0)),
                "action_risk_code": float(rng.choice([0.0, 1.0])),
            }
        row["label"] = "SUSPICIOUS"
        row["label_id"] = LABEL_TO_ID["SUSPICIOUS"]
        row["scenario"] = f"suspicious_{scenario}"
        rows.append(row)

    # 3. DANGEROUS scenarios: brute force burst, ransomware, lateral movement/reverse shell, credential dumping
    for _ in range(n_dangerous):
        scenario = rng.choice(["brute_force", "ransomware", "reverse_shell", "cred_dump"], p=[0.28, 0.24, 0.24, 0.24])
        hour = float(rng.integers(0, 24))

        if scenario == "brute_force":
            row = {
                "event_category_code": 3.0,
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(35, 15), 5, 95)),
                "memory_percent": float(np.clip(rng.normal(35, 12), 10, 85)),
                "is_privileged": 1.0,
                "auth_failed_flag": 1.0,
                "auth_failure_count_window": float(rng.integers(9, 40)),
                "suspicious_keyword_count": float(rng.integers(2, 5)),
                "suspicious_process_flag": float(rng.random() < 0.45),
                "benign_app_flag": 0.0,
                "dst_port_risk": float(rng.choice([0.7, 1.0], p=[0.7, 0.3])),
                "external_ip_flag": float(rng.random() < 0.8),
                "network_connection_flag": 1.0,
                "command_line_length": float(np.clip(rng.normal(140, 45), 50, 360)),
                "entropy_score": float(np.clip(rng.normal(4.5, 0.45), 3.4, 6.2)),
                "action_risk_code": 2.0,
            }
        elif scenario == "ransomware":
            row = {
                "event_category_code": float(rng.choice([0.0, 1.0])),
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(86, 9), 60, 100)),
                "memory_percent": float(np.clip(rng.normal(72, 13), 40, 98)),
                "is_privileged": 1.0,
                "auth_failed_flag": 0.0,
                "auth_failure_count_window": 0.0,
                "suspicious_keyword_count": float(rng.integers(2, 6)),
                "suspicious_process_flag": float(rng.random() < 0.7),
                "benign_app_flag": 0.0,
                "dst_port_risk": float(rng.choice([0.0, 0.7, 1.0], p=[0.3, 0.25, 0.45])),
                "external_ip_flag": float(rng.random() < 0.65),
                "network_connection_flag": float(rng.random() < 0.6),
                "command_line_length": float(np.clip(rng.normal(240, 75), 70, 500)),
                "entropy_score": float(np.clip(rng.normal(5.3, 0.55), 4.0, 7.2)),
                "action_risk_code": 2.0,
            }
        elif scenario == "reverse_shell":
            row = {
                "event_category_code": float(rng.choice([0.0, 2.0])),
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(42, 18), 8, 95)),
                "memory_percent": float(np.clip(rng.normal(38, 15), 8, 85)),
                "is_privileged": float(rng.random() < 0.75),
                "auth_failed_flag": 0.0,
                "auth_failure_count_window": 0.0,
                "suspicious_keyword_count": float(rng.integers(2, 5)),
                "suspicious_process_flag": 1.0,
                "benign_app_flag": 0.0,
                "dst_port_risk": 1.0,
                "external_ip_flag": 1.0,
                "network_connection_flag": 1.0,
                "command_line_length": float(np.clip(rng.normal(210, 80), 45, 500)),
                "entropy_score": float(np.clip(rng.normal(5.1, 0.55), 3.8, 7.0)),
                "action_risk_code": 2.0,
            }
        else:  # cred_dump / privilege escalation
            row = {
                "event_category_code": float(rng.choice([0.0, 3.0])),
                "hour_of_day": hour,
                "cpu_percent": float(np.clip(rng.normal(48, 20), 10, 96)),
                "memory_percent": float(np.clip(rng.normal(46, 16), 12, 92)),
                "is_privileged": 1.0,
                "auth_failed_flag": float(rng.random() < 0.4),
                "auth_failure_count_window": float(rng.integers(0, 8)),
                "suspicious_keyword_count": float(rng.integers(2, 6)),
                "suspicious_process_flag": float(rng.random() < 0.8),
                "benign_app_flag": 0.0,
                "dst_port_risk": float(rng.choice([0.0, 0.7, 1.0], p=[0.25, 0.45, 0.3])),
                "external_ip_flag": float(rng.random() < 0.55),
                "network_connection_flag": float(rng.random() < 0.55),
                "command_line_length": float(np.clip(rng.normal(195, 70), 50, 480)),
                "entropy_score": float(np.clip(rng.normal(4.9, 0.5), 3.8, 6.8)),
                "action_risk_code": 2.0,
            }
        row["label"] = "DANGEROUS"
        row["label_id"] = LABEL_TO_ID["DANGEROUS"]
        row["scenario"] = f"dangerous_{scenario}"
        rows.append(row)

    df = pd.DataFrame(rows)
    # Shuffle deterministically
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Inject small realistic boundary ambiguity (~2% label flip between adjacent classes)
    # so models aren't artificially scoring 100.0%
    flip_idx = rng.choice(len(df), size=int(len(df) * 0.025), replace=False)
    for idx in flip_idx:
        cur = int(df.at[idx, "label_id"])
        if cur == 0:
            df.at[idx, "label_id"] = 1
            df.at[idx, "label"] = "SUSPICIOUS"
        elif cur == 2:
            df.at[idx, "label_id"] = 1
            df.at[idx, "label"] = "SUSPICIOUS"
        else:
            nxt = int(rng.choice([0, 2]))
            df.at[idx, "label_id"] = nxt
            df.at[idx, "label"] = "BENIGN" if nxt == 0 else "DANGEROUS"

    ordered_cols = FEATURE_NAMES + ["label", "label_id", "scenario"]
    df = df[ordered_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
