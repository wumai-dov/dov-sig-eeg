"""Dataset loading and synthetic data generation.

The expected HDF5 layout (as produced by the original exam data file):

* ``X_eeg``      : ``float32 [n_windows, n_eeg_ch, n_samples]`` (volts)
* ``X_ecg``      : ``float32 [n_windows, 1, n_samples]``        (volts)
* ``y``          : integer stage label per window (0 interictal / 1 pre-ictal / 2 ictal)
* ``patient_id`` : integer subject id per window
* attr ``fs``           : sampling rate in Hz
* attr ``eeg_channels`` : channel names (bytes or str)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import h5py
import numpy as np

from .config import STANDARD_19_CH


@dataclass
class SignalDataset:
    """Container for multimodal EEG/ECG window data."""

    X_eeg: np.ndarray          # [n_windows, n_eeg_ch, n_samples], volts
    X_ecg: np.ndarray          # [n_windows, 1, n_samples], volts
    y: np.ndarray              # [n_windows] stage labels 0/1/2
    patient_id: np.ndarray     # [n_windows] subject ids
    fs: int                    # sampling rate (Hz)
    ch_names: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.ch_names:
            self.ch_names = [f"ch{i}" for i in range(self.X_eeg.shape[1])]

    @property
    def n_windows(self) -> int:
        return int(self.X_eeg.shape[0])


def load_exam_h5(path: str | Path) -> SignalDataset:
    """Load an exam-style HDF5 file into a :class:`SignalDataset`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"HDF5 dataset not found: {path}")
    with h5py.File(path, "r") as f:
        X_eeg = f["X_eeg"][:]
        X_ecg = f["X_ecg"][:]
        y = f["y"][:]
        patient_id = f["patient_id"][:]
        fs = int(f.attrs["fs"])
        ch_names = [
            c.decode("utf-8") if isinstance(c, bytes) else str(c)
            for c in f.attrs["eeg_channels"]
        ]
    return SignalDataset(X_eeg=X_eeg, X_ecg=X_ecg, y=y, patient_id=patient_id, fs=fs, ch_names=ch_names)


def _synth_eeg_window(fs: int, n_samples: int, stage: int, rng: np.random.Generator) -> np.ndarray:
    """One EEG window (volts) whose theta/beta power grows with stage severity."""
    t = np.arange(n_samples) / fs
    # Stage-dependent theta (4-8 Hz) amplitude: strongest during ictal periods.
    theta_amp = {0: 3e-6, 1: 8e-6, 2: 25e-6}[stage]
    beta_amp = {0: 1.5e-6, 1: 2.5e-6, 2: 5e-6}[stage]
    sig = np.zeros(n_samples)
    for _ in range(6):  # a few theta oscillations with drifting phase
        f = rng.uniform(4.0, 8.0)
        sig += theta_amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    for _ in range(8):  # beta background
        f = rng.uniform(13.0, 30.0)
        sig += beta_amp * 0.5 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    sig += rng.normal(0, 2e-6, size=n_samples)  # sensor noise
    return sig.astype(np.float32)


def _synth_ecg_window(fs: int, n_samples: int, stage: int, rng: np.random.Generator) -> np.ndarray:
    """One ECG window (volts) built from Gaussian QRS pulses at stage-dependent BPM."""
    bpm = {0: 70.0, 1: 88.0, 2: 110.0}[stage]
    t = np.arange(n_samples) / fs
    period = 60.0 / bpm
    sig = np.zeros(n_samples)
    beat = 0.0
    while beat < n_samples / fs:
        width = 0.020  # 20 ms QRS
        sig += 1.2e-4 * np.exp(-0.5 * ((t - beat) / width) ** 2)   # R peak
        sig -= 2.0e-5 * np.exp(-0.5 * ((t - beat - 0.09) / 0.05) ** 2)  # T wave dip
        beat += period * rng.uniform(0.95, 1.05)  # slight HRV jitter
    sig += rng.normal(0, 5e-6, size=n_samples)
    return sig.astype(np.float32)


def make_synthetic_dataset(
    n_patients: int = 2,
    windows_per_stage: int = 32,
    ictal_windows: int = 128,
    window_seconds: float = 4.0,
    fs: int = 256,
    ch_names: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> SignalDataset:
    """Generate a small self-contained multimodal dataset.

    Useful for tests, demos and CI: window counts mirror the real file's
    structure (interictal / pre-ictal / ictal blocks per patient) while signal
    amplitudes are physiologically plausible (tens of uV for EEG, ~0.1 mV ECG).
    """
    rng = np.random.default_rng(seed)
    names = list(ch_names) if ch_names is not None else list(STANDARD_19_CH)
    n_eeg_ch = len(names)
    n_samples = int(round(window_seconds * fs))

    eeg_parts, ecg_parts, y_parts, pid_parts = [], [], [], []
    for pid in range(n_patients):
        for stage, n_win in ((0, windows_per_stage), (1, windows_per_stage), (2, ictal_windows)):
            for _ in range(n_win):
                eeg = np.stack(
                    [_synth_eeg_window(fs, n_samples, stage, rng) for _ in range(n_eeg_ch)]
                )
                ecg = _synth_ecg_window(fs, n_samples, stage, rng)[None, :]
                eeg_parts.append(eeg)
                ecg_parts.append(ecg)
                y_parts.append(stage)
                pid_parts.append(pid)

    return SignalDataset(
        X_eeg=np.stack(eeg_parts).astype(np.float32),
        X_ecg=np.stack(ecg_parts).astype(np.float32),
        y=np.asarray(y_parts, dtype=np.int64),
        patient_id=np.asarray(pid_parts, dtype=np.int64),
        fs=fs,
        ch_names=names,
    )


__all__ = ["SignalDataset", "load_exam_h5", "make_synthetic_dataset"]
