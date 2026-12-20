"""Global constants for :mod:`dov_sig_eeg`.

All frequency values are in Hz, following the conventions of the original
analysis notebook (exam paper A, 19-channel EEG + single-lead ECG, fs = 256 Hz).
"""
from __future__ import annotations

# Random seed used everywhere so that augmentation and training are reproducible.
DEFAULT_SEED = 42

# Passbands used by the zero-phase denoising stage.
EEG_BAND = (0.5, 45.0)   # EEG: typical clinical band
ECG_BAND = (0.5, 35.0)   # ECG: QRS energy sits below ~35 Hz

# Centre frequency of the power-line notch filter (China / Europe mains).
POWERLINE_HZ = 50.0

# EEG channel highlighted in the single-channel figures of the original notebook.
DEFAULT_TARGET_CH = "T3"  # left temporal electrode in the 10-20 system

# Three physiological stages present in the dataset.
#   0 = interictal, 1 = pre-ictal, 2 = ictal
STAGE_NAMES = ("interictal", "preictal", "ictal")

# Labels used after the binary (interictal vs ictal) remapping.
BINARY_CLASS_NAMES = ("Interictal (0)", "Ictal (1)")

# Standard 10-20 electrode layout used to synthesise demo data.  The real
# exam file stores its own channel order in ``f.attrs["eeg_channels"]``.
STANDARD_19_CH = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ",
]

# Homotopic left/right electrode pairs used for the hemispheric-asymmetry features.
HEMISPHERE_PAIRS = [
    ("FP1", "FP2"), ("F3", "F4"), ("C3", "C4"), ("P3", "P4"),
    ("O1", "O2"), ("F7", "F8"), ("T3", "T4"), ("T5", "T6"),
]

# Clinical frequency bands used by the spectral-spatial feature extractor.
EEG_FREQ_BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]

__all__ = [
    "DEFAULT_SEED",
    "EEG_BAND",
    "ECG_BAND",
    "POWERLINE_HZ",
    "DEFAULT_TARGET_CH",
    "STAGE_NAMES",
    "BINARY_CLASS_NAMES",
    "STANDARD_19_CH",
    "HEMISPHERE_PAIRS",
    "EEG_FREQ_BANDS",
]
