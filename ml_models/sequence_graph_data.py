"""
Synthetic sequence and graph generators for training BiLSTM-GRU, Transformer,
and the 2-layer GAT attack correlation model.

IMPORTANT:
All generated data represents controlled synthetic scenarios and MUST NOT be
presented as real-world cybersecurity detection benchmarks.
"""
from typing import Dict, List, Tuple

import numpy as np

from ml_models.deep_models import GNN_NODE_FEAT_DIM, NODE_TYPE_TO_IDX
from ml_models.feature_engineering import FEATURE_NAMES, LABEL_TO_ID

N_FEATURES = len(FEATURE_NAMES)


def _benign_step(rng: np.random.Generator) -> np.ndarray:
    cat = float(rng.choice([0.0, 1.0, 2.0, 3.0], p=[0.45, 0.2, 0.2, 0.15]))
    return np.array([
        cat,
        float(rng.integers(7, 23)),
        float(np.clip(rng.normal(13, 9), 0.1, 55)),
        float(np.clip(rng.normal(24, 14), 2, 72)),
        float(rng.random() < 0.02),
        0.0,
        0.0,
        0.0,
        0.0,
        float(rng.random() < 0.82),
        0.2 if cat == 2.0 else 0.0,
        float(cat == 2.0 and rng.random() < 0.6),
        float(cat == 2.0),
        float(np.clip(rng.normal(48, 22), 10, 150)),
        float(np.clip(rng.normal(3.65, 0.35), 2.3, 4.7)),
        0.0,
    ], dtype=np.float32)


def _suspicious_step(rng: np.random.Generator, kind: str = "auth") -> np.ndarray:
    if kind == "auth":
        return np.array([
            3.0,
            float(rng.integers(0, 24)),
            float(np.clip(rng.normal(18, 9), 2, 55)),
            float(np.clip(rng.normal(26, 10), 4, 62)),
            float(rng.random() < 0.4),
            1.0,
            float(rng.integers(2, 8)),
            float(rng.choice([1.0, 2.0])),
            0.0,
            0.0,
            0.7,
            float(rng.random() < 0.55),
            1.0,
            float(np.clip(rng.normal(98, 30), 30, 240)),
            float(np.clip(rng.normal(4.2, 0.4), 3.1, 5.4)),
            2.0,
        ], dtype=np.float32)
    elif kind == "sudo":
        return np.array([
            0.0,
            float(rng.integers(0, 24)),
            float(np.clip(rng.normal(34, 15), 4, 80)),
            float(np.clip(rng.normal(35, 13), 6, 75)),
            1.0,
            float(rng.random() < 0.25),
            float(rng.integers(0, 3)),
            float(rng.choice([1.0, 2.0])),
            float(rng.random() < 0.25),
            0.0,
            0.0,
            0.0,
            0.0,
            float(np.clip(rng.normal(140, 45), 40, 320)),
            float(np.clip(rng.normal(4.5, 0.45), 3.3, 5.8)),
            1.0,
        ], dtype=np.float32)
    else:  # port probe / unusual outbound
        return np.array([
            2.0,
            float(rng.integers(0, 24)),
            float(np.clip(rng.normal(28, 12), 2, 70)),
            float(np.clip(rng.normal(28, 11), 5, 65)),
            0.0,
            0.0,
            0.0,
            float(rng.choice([0.0, 1.0, 2.0])),
            float(rng.random() < 0.35),
            0.0,
            float(rng.choice([0.7, 1.0], p=[0.7, 0.3])),
            1.0,
            1.0,
            float(np.clip(rng.normal(115, 38), 25, 280)),
            float(np.clip(rng.normal(4.35, 0.4), 3.2, 5.6)),
            1.0,
        ], dtype=np.float32)


def _dangerous_step(rng: np.random.Generator, stage: str = "proc") -> np.ndarray:
    if stage == "brute":
        return np.array([
            3.0, float(rng.integers(0, 24)),
            float(np.clip(rng.normal(38, 14), 8, 92)),
            float(np.clip(rng.normal(40, 12), 10, 82)),
            1.0, 1.0, float(rng.integers(9, 36)),
            float(rng.integers(2, 5)), float(rng.random() < 0.45), 0.0,
            0.7, 1.0, 1.0,
            float(np.clip(rng.normal(150, 45), 50, 360)),
            float(np.clip(rng.normal(4.6, 0.45), 3.5, 6.2)), 2.0,
        ], dtype=np.float32)
    elif stage == "c2":
        return np.array([
            2.0, float(rng.integers(0, 24)),
            float(np.clip(rng.normal(44, 16), 8, 92)),
            float(np.clip(rng.normal(42, 14), 8, 86)),
            float(rng.random() < 0.8), 0.0, 0.0,
            float(rng.integers(2, 5)), 1.0, 0.0,
            1.0, 1.0, 1.0,
            float(np.clip(rng.normal(210, 70), 50, 480)),
            float(np.clip(rng.normal(5.2, 0.5), 3.9, 7.0)), 2.0,
        ], dtype=np.float32)
    else:  # suspicious process / ransomware / cred dump
        return np.array([
            0.0, float(rng.integers(0, 24)),
            float(np.clip(rng.normal(76, 15), 35, 100)),
            float(np.clip(rng.normal(66, 14), 25, 96)),
            1.0, 0.0, 0.0,
            float(rng.integers(2, 6)), 1.0, 0.0,
            float(rng.choice([0.0, 0.7, 1.0])), float(rng.random() < 0.65),
            float(rng.random() < 0.65),
            float(np.clip(rng.normal(225, 70), 60, 500)),
            float(np.clip(rng.normal(5.25, 0.55), 4.0, 7.2)), 2.0,
        ], dtype=np.float32)


def generate_synthetic_sequences(
    n_sequences: int = 1800,
    seq_len: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      X: (n_sequences, seq_len, 16) float32 (zero-padded at the END)
      lengths: (n_sequences,) int64 actual sequence length (3..seq_len)
      masks: (n_sequences, seq_len) bool (True for valid steps)
      y: (n_sequences,) int64 class id (0=BENIGN, 1=SUSPICIOUS, 2=DANGEROUS)
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_sequences, seq_len, N_FEATURES), dtype=np.float32)
    lengths = np.zeros(n_sequences, dtype=np.int64)
    masks = np.zeros((n_sequences, seq_len), dtype=bool)
    y = np.zeros(n_sequences, dtype=np.int64)

    n_benign = int(n_sequences * 0.45)
    n_suspicious = int(n_sequences * 0.27)

    for i in range(n_sequences):
        actual_len = int(rng.integers(4, seq_len + 1))
        steps: List[np.ndarray] = []

        if i < n_benign:
            # Routine benign activity (occasional benign 1-step typo/spike noise)
            label = LABEL_TO_ID["BENIGN"]
            for _ in range(actual_len):
                steps.append(_benign_step(rng))
            if rng.random() < 0.08:
                # One harmless typo shouldn't turn a whole sequence malicious
                idx = int(rng.integers(0, actual_len))
                steps[idx][5] = 1.0
                steps[idx][6] = 1.0
                steps[idx][7] = 1.0

        elif i < n_benign + n_suspicious:
            label = LABEL_TO_ID["SUSPICIOUS"]
            n_anom = int(rng.integers(2, max(3, actual_len)))
            n_ben = max(0, actual_len - n_anom)
            for _ in range(n_ben):
                steps.append(_benign_step(rng))
            kind = str(rng.choice(["auth", "sudo", "probe"]))
            for _ in range(n_anom):
                steps.append(_suspicious_step(rng, kind=kind))
            # Mild noise: sometimes shuffle slightly
            if rng.random() < 0.25:
                rng.shuffle(steps)

        else:
            label = LABEL_TO_ID["DANGEROUS"]
            # Multi-stage attack chain: benign lead-in -> failed logins -> priv esc -> suspicious proc -> external C2
            chain_type = str(rng.choice(["multistage", "ransom_burst", "brute_to_shell"]))
            if chain_type == "multistage":
                core = [
                    _suspicious_step(rng, "auth"),
                    _suspicious_step(rng, "sudo"),
                    _dangerous_step(rng, "proc"),
                    _dangerous_step(rng, "c2"),
                ]
                actual_len = max(actual_len, 4)
                lead = actual_len - len(core)
                steps = [_benign_step(rng) for _ in range(lead)] + core
            elif chain_type == "ransom_burst":
                actual_len = max(actual_len, 4)
                lead = max(0, actual_len - 3)
                steps = [_benign_step(rng) for _ in range(lead)] + [
                    _suspicious_step(rng, "sudo"),
                    _dangerous_step(rng, "proc"),
                    _dangerous_step(rng, "proc"),
                ]
            else:
                actual_len = max(actual_len, 4)
                lead = max(0, actual_len - 4)
                steps = [_benign_step(rng) for _ in range(lead)] + [
                    _dangerous_step(rng, "brute"),
                    _dangerous_step(rng, "brute"),
                    _suspicious_step(rng, "sudo"),
                    _dangerous_step(rng, "c2"),
                ]

        steps = steps[-seq_len:]
        actual_len = len(steps)
        X[i, :actual_len, :] = np.stack(steps, axis=0)
        lengths[i] = actual_len
        masks[i, :actual_len] = True
        y[i] = label

    # Shuffle deterministically
    perm = rng.permutation(n_sequences)
    X, lengths, masks, y = X[perm], lengths[perm], masks[perm], y[perm]

    # Inject small realistic boundary ambiguity (~2.5%) so metrics aren't trivially 100%
    flip_idx = rng.choice(n_sequences, size=int(n_sequences * 0.025), replace=False)
    for idx in flip_idx:
        cur = int(y[idx])
        if cur == 0:
            y[idx] = 1
        elif cur == 2:
            y[idx] = 1
        else:
            y[idx] = int(rng.choice([0, 2]))

    return X, lengths, masks, y


def _make_node_feature(node_type: str, event_feat: np.ndarray) -> np.ndarray:
    one_hot = np.zeros(len(NODE_TYPES_REF), dtype=np.float32)
    one_hot[NODE_TYPE_TO_IDX[node_type]] = 1.0
    return np.concatenate([one_hot, event_feat.astype(np.float32)])


NODE_TYPES_REF = ["user", "host", "process", "ip"]


def generate_synthetic_graphs(n_graphs: int = 260, seed: int = 42) -> List[Dict]:
    """
    Generate synthetic 10-minute entity interaction graphs with injected multi-node attack campaigns.
    Each graph dict contains:
      node_features: (N, 20) float32
      adj: (N, N) float32 dense adjacency with self-loops
      edge_index: (2, E) int64 directed edges (each event relation)
      edge_labels: (E,) int64 (0=benign relation, 1=attack campaign edge)
      has_campaign: bool
    """
    rng = np.random.default_rng(seed)
    graphs: List[Dict] = []

    for g_idx in range(n_graphs):
        n_nodes = 0
        node_feats: List[np.ndarray] = []
        edges_src: List[int] = []
        edges_dst: List[int] = []
        edge_labels: List[int] = []

        def add_node(ntype: str, feat: np.ndarray) -> int:
            nonlocal n_nodes
            nid = n_nodes
            n_nodes += 1
            node_feats.append(_make_node_feature(ntype, feat))
            return nid

        def add_edge(u: int, v: int, lbl: int):
            edges_src.append(u)
            edges_dst.append(v)
            edge_labels.append(lbl)

        # Shared host node + 2..4 benign user/app/IP clusters
        host_id = add_node("host", _benign_step(rng))
        n_benign_clusters = int(rng.integers(2, 5))
        for _ in range(n_benign_clusters):
            b_feat = _benign_step(rng)
            u_id = add_node("user", b_feat)
            p_id = add_node("process", _benign_step(rng))
            ip_id = add_node("ip", _benign_step(rng))
            add_edge(u_id, host_id, 0)
            add_edge(host_id, p_id, 0)
            add_edge(p_id, ip_id, 0)
            if rng.random() < 0.5:
                p2_id = add_node("process", _benign_step(rng))
                add_edge(host_id, p2_id, 0)

        # Inject a coordinated multi-stage attack campaign in ~55% of graphs
        has_campaign = rng.random() < 0.55
        if has_campaign:
            atk_ip_feat = _dangerous_step(rng, "brute")
            atk_ip = add_node("ip", atk_ip_feat)
            target_user = add_node("user", _suspicious_step(rng, "auth"))
            susp_proc = add_node("process", _dangerous_step(rng, "proc"))
            c2_ip = add_node("ip", _dangerous_step(rng, "c2"))

            # Attack chain edges: attacker IP -> user -> host -> suspicious process -> C2 IP
            add_edge(atk_ip, target_user, 1)
            add_edge(target_user, host_id, 1)
            add_edge(host_id, susp_proc, 1)
            add_edge(susp_proc, c2_ip, 1)
            if rng.random() < 0.6:
                proc2 = add_node("process", _suspicious_step(rng, "sudo"))
                add_edge(target_user, proc2, 1)
                add_edge(proc2, susp_proc, 1)

        # Small realistic edge label noise (~2%)
        for e_i in range(len(edge_labels)):
            if rng.random() < 0.02:
                edge_labels[e_i] = 1 - edge_labels[e_i]

        adj = np.eye(n_nodes, dtype=np.float32)
        for u, v in zip(edges_src, edges_dst):
            adj[u, v] = 1.0
            adj[v, u] = 1.0

        graphs.append({
            "node_features": np.stack(node_feats, axis=0),
            "adj": adj,
            "edge_index": np.array([edges_src, edges_dst], dtype=np.int64),
            "edge_labels": np.array(edge_labels, dtype=np.int64),
            "has_campaign": has_campaign,
        })

    return graphs
