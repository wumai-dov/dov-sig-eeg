"""Reusable figure helpers mirroring the original notebook's eight figures.

Every function saves a PNG into ``out_dir`` and returns the file path.
``plt.show()`` is only called when ``show=True`` (default ``False``) so the
package stays usable on headless machines and in scripts.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from sklearn.metrics import (
    ConfusionMatrixDisplay, balanced_accuracy_score, confusion_matrix,
    recall_score, roc_auc_score, roc_curve,
)

from .config import BINARY_CLASS_NAMES, STAGE_NAMES


def _finish(fig, out_dir, name, show=False, dpi=130):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_eeg_time_domain(X_eeg, X_eeg_clean, sample_idx, ch_idx, ch_name, fs, out_dir, show=False):
    """Figures 1-1 / 1-2: raw vs denoised time-domain waveform of one window."""
    raw_uv = X_eeg[sample_idx, ch_idx] * 1e6
    cln_uv = X_eeg_clean[sample_idx, ch_idx] * 1e6
    t_axis = np.arange(len(raw_uv)) / fs
    paths = []

    plt.figure(figsize=(8, 3.6), dpi=130)
    plt.plot(t_axis, raw_uv, color="#d95f02", linewidth=1.0)
    plt.title(f"Fig 1-1: Raw EEG Time-Domain Waveform (Ch {ch_name})")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (uV)")
    plt.grid(True, alpha=0.3)
    paths.append(_finish(plt.gcf(), out_dir, "fig1_1_eeg_raw_time", show))

    plt.figure(figsize=(8, 3.6), dpi=130)
    plt.plot(t_axis, cln_uv, color="#1b9e77", linewidth=1.1)
    plt.title(f"Fig 1-2: Denoised EEG Time-Domain Waveform (Ch {ch_name})")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (uV)")
    plt.grid(True, alpha=0.3)
    paths.append(_finish(plt.gcf(), out_dir, "fig1_2_eeg_clean_time", show))
    return paths


def plot_eeg_psd(X_eeg, X_eeg_clean, sample_idx, ch_idx, ch_name, fs, out_dir, show=False):
    """Figures 1-3 / 1-4: raw vs denoised Welch PSD; returns notch attenuation in dB."""
    f_raw, psd_raw = signal.welch(X_eeg[sample_idx, ch_idx], fs=fs, nperseg=512)
    f_cln, psd_cln = signal.welch(X_eeg_clean[sample_idx, ch_idx], fs=fs, nperseg=512)
    psd_raw_db = 10 * np.log10(np.maximum(psd_raw, 1e-24))
    psd_cln_db = 10 * np.log10(np.maximum(psd_cln, 1e-24))
    # Shared y-axis from the 0-80 Hz visible part only.
    visible = np.stack([psd_raw_db, psd_cln_db])[:, f_raw <= 80]
    y_min, y_max = visible.min() - 3, visible.max() + 3
    paths = []

    plt.figure(figsize=(8, 3.6), dpi=130)
    plt.plot(f_raw, psd_raw_db, color="#d95f02", linewidth=1.3)
    plt.axvline(50.0, color="gray", linestyle="--", label="50 Hz")
    plt.xlim(0, 80)
    plt.ylim(y_min, y_max)
    plt.title(f"Fig 1-3: Raw EEG Frequency-Domain PSD (Ch {ch_name})")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (dB/Hz)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    paths.append(_finish(plt.gcf(), out_dir, "fig1_3_eeg_raw_freq", show))

    plt.figure(figsize=(8, 3.6), dpi=130)
    plt.plot(f_cln, psd_cln_db, color="#1b9e77", linewidth=1.3)
    plt.axvline(50.0, color="gray", linestyle="--", linewidth=1, label="50 Hz Notch Suppressed")
    plt.xlim(0, 80)
    plt.ylim(y_min, y_max)
    plt.title(f"Fig 1-4: Denoised EEG Frequency-Domain PSD (Ch {ch_name})")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (dB/Hz)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    paths.append(_finish(plt.gcf(), out_dir, "fig1_4_eeg_clean_freq", show))

    k50 = np.argmin(abs(f_raw - 50))
    return float(psd_raw_db[k50] - psd_cln_db[k50]), paths


def plot_confusion_matrices(predictions, y_test, out_dir, show=False, name="fig_5_confusion_matrices"):
    """Side-by-side confusion matrices for each model in ``predictions``."""
    fig, axes = plt.subplots(1, len(predictions), figsize=(9, 3.8))
    if len(predictions) == 1:
        axes = [axes]
    for ax, (model_name, pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        ConfusionMatrixDisplay(cm, display_labels=["Interictal", "Ictal"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(model_name)
        print(f"{model_name}: {fn}/{fn + tp} ictal windows missed, {fp}/{fp + tn} interictal false alarms.")
    return _finish(fig, out_dir, name, show)


def plot_three_stages(bio_stats, out_dir, show=False, name="fig_6_three_stages"):
    """Bar chart of theta power / beta power / mean BPM across the three stages."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, key, title, scale, unit in zip(
        axes, ["theta_power", "beta_power", "ecg_bpm"],
        [f"{bio_stats['target_channel']} theta (4-8 Hz)",
         f"{bio_stats['target_channel']} beta (13-30 Hz)", "Mean heart rate"],
        [1e12, 1e12, 1], ["Mean PSD (uV2/Hz)", "Mean PSD (uV2/Hz)", "BPM"]
    ):
        # PSD units contain voltage squared: V^2 -> uV^2 multiplies by 1e12; BPM stays as-is.
        values = [bio_stats[f"{stage}_{key}"] * scale for stage in STAGE_NAMES]
        bars = ax.bar(["Interictal", "Pre-ictal", "Ictal"], values,
                      color=["#547894", "#c08c32", "#aa4a39"])
        ax.bar_label(bars, fmt="%.1f")
        ax.set(ylabel=unit, title=title, ylim=(0, max(values) * 1.18))
        print(f"{title}: peak stage {STAGE_NAMES[int(np.argmax(values))]}, value {max(values):.2f} {unit}")
    return _finish(fig, out_dir, name, show)


def plot_model_metrics(scores, predictions, y_test, out_dir, show=False, name="fig_7_model_metrics"):
    """Grouped bars comparing ROC-AUC / balanced accuracy / ictal recall per model."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(3)
    for index, (model_name, pred) in enumerate(predictions.items()):
        values = [roc_auc_score(y_test, scores[model_name]),
                  balanced_accuracy_score(y_test, pred),
                  recall_score(y_test, pred, pos_label=1)]
        bars = ax.bar(x + (index - 0.5) * 0.35, values, width=0.35, label=model_name)
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
    ax.set_xticks(x, ["ROC-AUC", "Balanced accuracy", "Ictal recall"])
    ax.set(ylabel="Score", ylim=(0, 1.10), title="Held-out test fold | model comparison")
    ax.legend(loc="lower left")
    return _finish(fig, out_dir, name, show)


def plot_roc(scores, y_test, out_dir, show=False, name="fig_8_roc"):
    """ROC curves (ictal as positive class) for every entry in ``scores``."""
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for model_name, prob in scores.items():
        fpr, tpr, _ = roc_curve(y_test, prob, pos_label=1)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, label=f"{model_name}  AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
           ylabel="True positive rate", title="ROC | ictal as positive class")
    ax.legend(loc="lower right")
    return _finish(fig, out_dir, name, show)


__all__ = [
    "plot_eeg_time_domain",
    "plot_eeg_psd",
    "plot_confusion_matrices",
    "plot_three_stages",
    "plot_model_metrics",
    "plot_roc",
]
