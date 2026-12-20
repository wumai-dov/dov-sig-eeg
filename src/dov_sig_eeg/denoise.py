"""Zero-phase multimodal signal denoising.

Pipeline per window/channel (faithful to the original notebook):

1. linear detrend (removes baseline wander),
2. power-line IIR notch (50 Hz, Q = 30),
3. 4th-order Butterworth band-pass, applied with ``filtfilt`` so that
   no phase delay is introduced at spike onsets.

Filtering is executed in window batches to bound peak memory usage.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as signal

from .config import ECG_BAND, EEG_BAND, POWERLINE_HZ


def denoise_multimodal_signals(
    X_eeg: np.ndarray,
    X_ecg: np.ndarray,
    eeg_band: tuple[float, float] = EEG_BAND,
    ecg_band: tuple[float, float] = ECG_BAND,
    fs: int = 256,
    batch_size: int = 64,
    powerline_hz: float = POWERLINE_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Denoise EEG and ECG windows; returns ``(X_eeg_clean, X_ecg_clean)`` float32."""
    b_notch, a_notch = signal.iirnotch(powerline_hz, Q=30, fs=fs)
    b_eeg, a_eeg = signal.butter(4, eeg_band, btype="bandpass", fs=fs)
    b_ecg, a_ecg = signal.butter(4, ecg_band, btype="bandpass", fs=fs)

    X_eeg_clean = np.empty_like(X_eeg)
    X_ecg_clean = np.empty_like(X_ecg)

    for start in range(0, len(X_eeg), batch_size):
        end = min(start + batch_size, len(X_eeg))
        # axis=-1 filters each channel's own time axis.
        eeg_det = signal.detrend(X_eeg[start:end], axis=-1)
        ecg_det = signal.detrend(X_ecg[start:end], axis=-1)
        eeg_det = signal.filtfilt(b_notch, a_notch, eeg_det, axis=-1)
        ecg_det = signal.filtfilt(b_notch, a_notch, ecg_det, axis=-1)
        X_eeg_clean[start:end] = signal.filtfilt(b_eeg, a_eeg, eeg_det, axis=-1).astype(np.float32)
        X_ecg_clean[start:end] = signal.filtfilt(b_ecg, a_ecg, ecg_det, axis=-1).astype(np.float32)

    return X_eeg_clean, X_ecg_clean


__all__ = ["denoise_multimodal_signals"]
