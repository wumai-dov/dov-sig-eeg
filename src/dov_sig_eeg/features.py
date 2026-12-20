"""Physiological biomarkers and hand-crafted feature extraction.

* :func:`compute_three_stage_biomarkers` - T3 theta/beta power and mean ECG
  BPM per clinical stage (interictal / pre-ictal / ictal).
* :func:`build_ecg_features_and_2ch` - boundary-impulse-free 2-channel ECG
  (mV waveform + normalised QRS energy envelope) plus 4 HRV-derived cardiac
  features (BPM, SDNN, RMSSD, log QRS energy).
* :func:`extract_spectral_spatial_features` - 154-dim EEG descriptor
  (19 channels x [5 band log-powers + theta/beta ratio] + 8 pairs x 5
  hemispheric asymmetries) that keeps physical power magnitudes.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as signal

from .config import EEG_FREQ_BANDS, HEMISPHERE_PAIRS


def compute_three_stage_biomarkers(
    X_eeg_clean: np.ndarray,
    X_ecg_clean: np.ndarray,
    y_all: np.ndarray,
    ch_names: list,
    target_ch: str,
    fs: int = 256,
) -> dict:
    """Per-stage theta/beta power (target channel) and mean ECG BPM."""
    c_idx = ch_names.index(target_ch)
    freqs, psd = signal.welch(X_eeg_clean[:, c_idx, :], fs=fs, nperseg=512, axis=-1)
    theta_mask = (freqs >= 4.0) & (freqs <= 8.0)
    beta_mask = (freqs >= 13.0) & (freqs <= 30.0)

    nyq = 0.5 * fs
    b_qrs, a_qrs = signal.butter(3, [5.0 / nyq, 25.0 / nyq], btype="bandpass")
    ecg_qrs = signal.filtfilt(b_qrs, a_qrs, X_ecg_clean[:, 0, :], axis=-1)

    def estimate_mean_bpm(qrs_segments):
        bpms = []
        for seg in qrs_segments:
            # Differencing emphasises steep QRS slopes; squaring yields a
            # non-negative energy sequence on which peaks can be located.
            energy = np.diff(seg, prepend=seg[0]) ** 2
            peaks, _ = signal.find_peaks(
                energy, distance=int(0.35 * fs), prominence=np.percentile(energy, 92) * 0.4
            )
            if len(peaks) >= 2:
                bpm = 60.0 / np.mean(np.diff(peaks) / fs)
                if 45.0 <= bpm <= 165.0:
                    bpms.append(bpm)
        return float(np.mean(bpms)) if bpms else 0.0

    stats = {"target_channel": target_ch}
    for cls_id, cls_name in [(0, "interictal"), (1, "preictal"), (2, "ictal")]:
        stats[f"{cls_name}_theta_power"] = float(psd[y_all == cls_id][:, theta_mask].mean())
        stats[f"{cls_name}_beta_power"] = float(psd[y_all == cls_id][:, beta_mask].mean())
        stats[f"{cls_name}_ecg_bpm"] = estimate_mean_bpm(ecg_qrs[y_all == cls_id])
    return stats


def build_ecg_features_and_2ch(X_ecg_clean: np.ndarray, fs: int = 256):
    """Return ``(X_ecg_2ch [n,2,samples], cardiac_feats [n,4])``.

    The envelope is normalised per window to ``[0, ~3]`` so no start-of-window
    convolution impulse survives, keeping every R peak clearly visible.
    """
    n_samples = X_ecg_clean.shape[0]
    ch0 = (X_ecg_clean * 1e3).astype(np.float32)  # volts -> mV

    nyq = 0.5 * fs
    b_qrs, a_qrs = signal.butter(3, [5.0 / nyq, 25.0 / nyq], btype="bandpass")
    ecg_qrs = signal.filtfilt(b_qrs, a_qrs, X_ecg_clean[:, 0, :], axis=-1)

    diff_sq = np.diff(ecg_qrs, axis=-1, prepend=ecg_qrs[:, :1]) ** 2
    win_len = max(int(0.08 * fs), 3)
    kernel = np.ones(win_len, dtype=np.float32) / win_len
    env = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=-1, arr=diff_sq)
    env_norm = (env / (np.percentile(env, 95, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)
    X_ecg_2ch = np.concatenate([ch0, env_norm[:, None, :]], axis=1)

    cardiac_feats = np.zeros((n_samples, 4), dtype=np.float32)
    for i in range(n_samples):
        e_seg = diff_sq[i]
        peaks, _ = signal.find_peaks(
            e_seg, distance=int(0.35 * fs), prominence=np.percentile(e_seg, 90) * 0.35
        )
        if len(peaks) >= 2:
            rr_ms = (np.diff(peaks) / fs) * 1000.0
            bpm = 60000.0 / np.mean(rr_ms)
            sdnn = np.std(rr_ms)
            rmssd = np.sqrt(np.mean(np.diff(rr_ms) ** 2)) if len(rr_ms) >= 2 else 0.0
        else:
            bpm, sdnn, rmssd = 75.0, 30.0, 25.0  # physiological fallbacks
        qrs_log_energy = np.log10(np.mean(e_seg) + 1e-18) + 10.0
        cardiac_feats[i] = [bpm / 100.0, sdnn / 100.0, rmssd / 100.0, qrs_log_energy]

    return X_ecg_2ch, cardiac_feats


def extract_spectral_spatial_features(X_eeg_clean, ch_names, fs=256, batch_size=1024):
    """Compute band powers, theta/beta ratios and left/right differences."""
    n_windows, n_channels, _ = X_eeg_clean.shape
    pairs = [(ch_names.index(left), ch_names.index(right)) for left, right in HEMISPHERE_PAIRS]
    features = np.empty((n_windows, n_channels * 6 + len(pairs) * 5), dtype=np.float32)
    for start in range(0, n_windows, batch_size):
        batch = X_eeg_clean[start:start + batch_size]
        freqs, psd = signal.welch(batch * 1e6, fs=fs, nperseg=256, axis=-1)
        powers = np.stack([
            psd[..., (freqs >= low) & (freqs <= high)].mean(axis=-1)
            for low, high in EEG_FREQ_BANDS
        ], axis=-1)
        log_powers = np.log10(powers + 1e-6)
        theta_beta = np.log10((powers[..., 1] + 1e-6) / (powers[..., 3] + 1e-6))
        asymmetry = [log_powers[:, left] - log_powers[:, right] for left, right in pairs]
        features[start:start + len(batch)] = np.concatenate(
            [log_powers.reshape(len(batch), -1), theta_beta, *asymmetry], axis=-1
        )
    return features
