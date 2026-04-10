"""
model.py
Deep Neural Network for tabular churn prediction (PyTorch).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual dense block for stabilising deep tabular networks."""

    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class ChurnNet(nn.Module):
    """
    Deep tabular network with:
    - Input projection
    - Stack of residual blocks
    - Dropout regularisation
    - Sigmoid output (churn probability)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = [256, 256, 128, 128, 64],
        dropout: float = 0.3,
    ):
        super().__init__()

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Residual blocks at first hidden size
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dims[0], dropout) for _ in range(2)]
        )

        # Narrowing MLP
        layers = []
        in_dim = hidden_dims[0]
        for out_dim in hidden_dims[1:]:
            layers += [
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

        # Output head
        self.head = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.res_blocks:
            x = block(x)
        x = self.mlp(x)
        return torch.sigmoid(self.head(x)).squeeze(1)


# ── Focal Loss (handles class imbalance better than BCE) ─────────────────────

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, preds: torch.Tensor, targets: torch.Tensor):
        bce = F.binary_cross_entropy(preds, targets, reduction="none")
        pt = torch.where(targets == 1, preds, 1 - preds)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()