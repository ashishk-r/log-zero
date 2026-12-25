"""
Shared Pure-PyTorch Deep Learning Architectures for LogZero.

Models:
1. EventAutoencoder: 16 -> 32 -> 16 -> 8 -> 16 -> 32 -> 16 (trained on BENIGN rows only)
2. BiLSTMGRUClassifier: BiLSTM(64) -> GRU(64) -> Dense -> 3 classes
3. CompactTransformerClassifier: 2-layer, 4-head, d_model=64 Transformer encoder -> mean-pool -> 3 classes
4. AttackCorrelationGAT: Pure-PyTorch 2-layer Graph Attention Network with dense adjacency matrix

Used identically by train_models.py, verify_models.py, and backend/app/services/ml_inference.py.
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NODE_TYPES = ["user", "host", "process", "ip"]
NODE_TYPE_TO_IDX = {t: i for i, t in enumerate(NODE_TYPES)}
GNN_NODE_FEAT_DIM = len(NODE_TYPES) + 16  # 4 one-hot node type + 16 event features = 20


def get_device(prefer_mps: bool = True) -> torch.device:
    """Return Apple MPS device when available and fully functional (including GRU kernels), otherwise CPU."""
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            dev = torch.device("mps")
            _ = torch.zeros(1, device=dev)
            test_gru = nn.GRU(2, 2, batch_first=True).to(dev)
            _ = test_gru(torch.zeros(1, 2, 2, device=dev))
            return dev
        except Exception:
            pass
    return torch.device("cpu")


class EventAutoencoder(nn.Module):
    """
    Symmetric Autoencoder for unsupervised anomaly detection.
    Architecture: 16 -> 32 -> 16 -> 8 -> 16 -> 32 -> 16
    """

    def __init__(self, input_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def reconstruction_errors(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.forward(x)
        return torch.mean((recon - x) ** 2, dim=-1)


class BiLSTMGRUClassifier(nn.Module):
    """
    Sequence model for multi-stage attack detection.
    Architecture: BiLSTM(hidden=64) -> GRU(hidden=64) -> Dense -> 3 classes (softmax at inference)
    """

    def __init__(self, input_dim: int = 16, hidden_dim: int = 64, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        lstm_out, _ = self.bilstm(x)
        gru_out, _ = self.gru(lstm_out)
        if lengths is not None:
            idx = (lengths.clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, gru_out.size(-1))
            pooled = gru_out.gather(1, idx).squeeze(1)
        else:
            pooled = gru_out[:, -1, :]
        return self.head(pooled)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 64, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class CompactTransformerClassifier(nn.Module):
    """
    Compact Transformer Encoder over event sequences.
    Architecture: Linear(16->64) + PositionalEncoding -> 2x TransformerEncoderLayer(d_model=64, nhead=4) -> mean-pool -> 3 classes
    """

    def __init__(
        self,
        input_dim: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model=d_model, max_len=64)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, L, input_dim)
        mask: optional boolean tensor (B, L) where True = valid (non-padded) step
        """
        h = self.pos_encoding(self.input_proj(x))
        src_key_padding_mask = (~mask) if mask is not None else None
        out = self.encoder(h, src_key_padding_mask=src_key_padding_mask)
        if mask is not None:
            weights = mask.unsqueeze(-1).float()
            pooled = (out * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        else:
            pooled = out.mean(dim=1)
        return self.classifier(self.norm(pooled))


class DenseGATLayer(nn.Module):
    """
    Pure-PyTorch multi-head Graph Attention Layer operating on a dense adjacency matrix.
    Avoids torch_geometric dependency on macOS.
    """

    def __init__(self, in_features: int, out_features: int, n_heads: int = 4, concat: bool = True, dropout: float = 0.1, alpha: float = 0.2):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.concat = concat
        self.dropout = dropout

        self.W = nn.Linear(in_features, out_features * n_heads, bias=False)
        self.a_src = nn.Parameter(torch.empty(n_heads, out_features))
        self.a_dst = nn.Parameter(torch.empty(n_heads, out_features))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.leaky_relu = nn.LeakyReLU(alpha)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: (N, in_features)
        adj: (N, N) binary/weighted adjacency matrix (include self-loops)
        """
        N = x.size(0)
        h = self.W(x).view(N, self.n_heads, self.out_features)  # (N, H, F)

        e_src = (h * self.a_src.unsqueeze(0)).sum(dim=-1)  # (N, H)
        e_dst = (h * self.a_dst.unsqueeze(0)).sum(dim=-1)  # (N, H)

        # Pairwise attention logits: (H, N, N)
        e = self.leaky_relu(e_src.T.unsqueeze(2) + e_dst.T.unsqueeze(1))

        mask = (adj > 0).unsqueeze(0)  # (1, N, N)
        neg_inf = torch.tensor(-1e9, device=x.device, dtype=e.dtype)
        e = torch.where(mask, e, neg_inf)

        attn = F.softmax(e, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        # Aggregate neighbor features: (H, N, N) @ (H, N, F) -> (H, N, F)
        h_t = h.permute(1, 0, 2)
        out = torch.bmm(attn, h_t).permute(1, 0, 2)  # (N, H, F)

        if self.concat:
            return F.elu(out.reshape(N, self.n_heads * self.out_features))
        return F.elu(out.mean(dim=1))


class AttackCorrelationGAT(nn.Module):
    """
    2-layer Pure-PyTorch Graph Attention Network for attack campaign correlation.
    Takes typed entity node features (users, hosts, processes, IPs) + dense adjacency matrix,
    and outputs per-edge campaign correlation logits (0=benign relation, 1=correlated campaign).
    """

    def __init__(self, node_feat_dim: int = GNN_NODE_FEAT_DIM, hidden_dim: int = 16, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.gat1 = DenseGATLayer(node_feat_dim, hidden_dim, n_heads=n_heads, concat=True, dropout=dropout)
        self.gat2 = DenseGATLayer(hidden_dim * n_heads, 32, n_heads=2, concat=False, dropout=dropout)
        self.edge_mlp = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def encode_nodes(self, node_features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.gat1(node_features, adj)
        return self.gat2(h, adj)

    def forward(
        self,
        node_features: torch.Tensor,
        adj: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        edge_index: (2, E) LongTensor of [src_idx, dst_idx]
        Returns: (E, 2) logits
        """
        h = self.encode_nodes(node_features, adj)
        src_h = h[edge_index[0]]
        dst_h = h[edge_index[1]]
        edge_repr = torch.cat([src_h, dst_h], dim=-1)
        return self.edge_mlp(edge_repr)
