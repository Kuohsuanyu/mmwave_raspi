"""
model.py — SimpleCNNGRU  (Heart Rate Estimation)
=================================================
Architecture:
  Stem  : Conv1d(1→32, k=7, s=2) → BN → ReLU   [600→300]
  Stage1: Conv1d(32→64, k=5, s=2) → BN → ReLU  [300→150]
  Stage2: Conv1d(64→128, k=3, s=2) → BN → ReLU [150→75]
  GRU   : BiGRU(128→64×2=128), 75 timesteps
  Head  : AvgPool + MaxPool → concat → Linear(256→64) → Linear(64→1)

Input : (B, 1, 600)  — Hilbert envelope, 30 s @ 20 Hz
Output: (B, 1)       — Heart rate (BPM)
Params: ~185 K
"""

import torch
import torch.nn as nn


class SimpleCNNGRU(nn.Module):
    def __init__(self, in_channels=1, gru_hidden=64, n_outputs=1,
                 dropout=0.2, bidirectional=True):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=128, hidden_size=gru_hidden, num_layers=1,
            batch_first=True, bidirectional=bidirectional,
        )
        gru_out = gru_hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(gru_out * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = x.transpose(1, 2)
        x, _ = self.gru(x)
        avg = x.mean(dim=1)
        mx  = x.max(dim=1).values
        x   = torch.cat([avg, mx], dim=-1)
        return self.head(x)


def build_model():
    return SimpleCNNGRU(in_channels=1, gru_hidden=64, n_outputs=1,
                        dropout=0.2, bidirectional=True)
