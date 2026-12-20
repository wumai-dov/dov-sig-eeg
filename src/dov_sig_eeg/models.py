"""PyTorch models and dataset wrappers.

* :class:`BioMultimodalDataset` - window tensor dataset with optional
  train-only augmentation (random amplitude scaling + Gaussian noise).
* :class:`EEGOnlyNet` - single-modality EEG baseline (dual-rate Conv1d + GRU
  + spectral MLP).
* :class:`MultimodalEpilepsyNet` - EEG + ECG cross-modal gated fusion network
  (< 800k parameters): EEG and ECG branches, multi-head cross-attention with
  EEG as query, sigmoid gate blending, plus spectral and cardiac MLPs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class BioMultimodalDataset(Dataset):
    """Tensor dataset; random augmentation is active only for training."""

    def __init__(self, eeg, ecg, spec, card, y, is_train=True):
        self.eeg = eeg
        self.ecg = ecg
        self.spec = spec
        self.card = card
        self.y = y
        self.is_train = is_train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        eeg_x = self.eeg[idx].copy()
        ecg_x = self.ecg[idx].copy()
        spec_x = self.spec[idx].copy()
        card_x = self.card[idx].copy()

        if self.is_train:  # augmentation only at train-time sampling
            scale = np.random.uniform(0.90, 1.10)
            eeg_x = eeg_x * scale + np.random.normal(0, 0.03, size=eeg_x.shape).astype(np.float32)
            ecg_x = ecg_x * scale + np.random.normal(0, 0.03, size=ecg_x.shape).astype(np.float32)

        return (
            torch.tensor(eeg_x, dtype=torch.float32),
            torch.tensor(ecg_x, dtype=torch.float32),
            torch.tensor(spec_x, dtype=torch.float32),
            torch.tensor(card_x, dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


class EEGOnlyNet(nn.Module):
    """Scheme 1: unimodal EEG baseline model."""

    def __init__(self, eeg_ch=19, spec_dim=154, num_classes=2):
        super().__init__()
        self.conv_fast = nn.Sequential(
            nn.Conv1d(eeg_ch, 32, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.conv_slow = nn.Sequential(
            nn.Conv1d(eeg_ch, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.spec_mlp = nn.Sequential(
            nn.Linear(spec_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, eeg, spec):
        # Concatenate fast/slow conv features, then feed [batch, time, feat] to the GRU.
        t_feat = torch.cat([self.conv_fast(eeg), self.conv_slow(eeg)], dim=1)
        t_seq, _ = self.gru(t_feat.transpose(1, 2))
        s_feat = self.spec_mlp(spec)
        return self.classifier(torch.cat([t_seq.mean(dim=1), s_feat], dim=1))


class MultimodalEpilepsyNet(nn.Module):
    """Scheme 2: EEG + ECG (2-channel envelope + HRV features) cross-modal gated fusion."""

    def __init__(self, eeg_ch=19, ecg_ch=2, spec_dim=154, card_dim=4, num_classes=2):
        super().__init__()
        self.eeg_fast = nn.Sequential(
            nn.Conv1d(eeg_ch, 32, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.eeg_slow = nn.Sequential(
            nn.Conv1d(eeg_ch, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.eeg_gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)

        self.ecg_enc = nn.Sequential(
            nn.Conv1d(ecg_ch, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.ecg_gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)

        self.cross_attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.gate = nn.Linear(256, 128)

        self.spec_mlp = nn.Sequential(
            nn.Linear(spec_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.card_mlp = nn.Sequential(
            nn.Linear(card_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 + 64 + 32, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, eeg, ecg, spec, card):
        eeg_feat = torch.cat([self.eeg_fast(eeg), self.eeg_slow(eeg)], dim=1)
        eeg_seq, _ = self.eeg_gru(eeg_feat.transpose(1, 2))

        ecg_feat = self.ecg_enc(ecg)
        ecg_seq, _ = self.ecg_gru(ecg_feat.transpose(1, 2))

        # EEG is the query; per-EEG-timestep context is pulled from ECG keys/values.
        attn_out, _ = self.cross_attn(query=eeg_seq, key=ecg_seq, value=ecg_seq)
        e_pool = eeg_seq.mean(dim=1)
        a_pool = attn_out.mean(dim=1)
        # Gate in (0, 1): closer to 1 -> fusion relies more on EEG's own representation.
        z = torch.sigmoid(self.gate(torch.cat([e_pool, a_pool], dim=1)))
        mm_fused = z * e_pool + (1.0 - z) * a_pool

        s_feat = self.spec_mlp(spec)
        c_feat = self.card_mlp(card)
        return self.classifier(torch.cat([mm_fused, s_feat, c_feat], dim=1))


__all__ = ["BioMultimodalDataset", "EEGOnlyNet", "MultimodalEpilepsyNet"]
