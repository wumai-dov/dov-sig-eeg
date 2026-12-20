"""dov-sig-eeg: multimodal EEG + ECG epilepsy analysis toolkit.

Public API
----------
Lightweight (numpy/scipy/matplotlib only, imported eagerly)::

    SignalDataset, load_exam_h5, make_synthetic_dataset
    denoise_multimodal_signals
    compute_three_stage_biomarkers, build_ecg_features_and_2ch,
    extract_spectral_spatial_features
    select_event_windows, grouped_train_test_split,
    fit_standardizer, apply_standardizer
    plot_* figure helpers

Heavy (imports torch on first access)::

    BioMultimodalDataset, EEGOnlyNet, MultimodalEpilepsyNet
    train_model, evaluate_scores, resolve_device, set_seed, forward_batch
    run_pipeline            # one-call end-to-end analysis

Example
-------
>>> import dov_sig_eeg as dse
>>> result = dse.run_pipeline(data_path="exam_data_A.h5", out_dir="outputs")
>>> result["metrics"]["EEG+ECG"]["roc_auc"]
"""
from __future__ import annotations

import importlib

from .config import (  # noqa: F401
    BINARY_CLASS_NAMES,
    DEFAULT_SEED,
    DEFAULT_TARGET_CH,
    ECG_BAND,
    EEG_BAND,
    EEG_FREQ_BANDS,
    HEMISPHERE_PAIRS,
    POWERLINE_HZ,
    STAGE_NAMES,
    STANDARD_19_CH,
)
from .data import SignalDataset, load_exam_h5, make_synthetic_dataset  # noqa: F401
from .denoise import denoise_multimodal_signals  # noqa: F401
from .features import (  # noqa: F401
    build_ecg_features_and_2ch,
    compute_three_stage_biomarkers,
    extract_spectral_spatial_features,
)
from .plots import (  # noqa: F401
    plot_confusion_matrices,
    plot_eeg_psd,
    plot_eeg_time_domain,
    plot_model_metrics,
    plot_roc,
    plot_three_stages,
)
from .splitting import (  # noqa: F401
    apply_standardizer,
    fit_standardizer,
    grouped_train_test_split,
    select_event_windows,
)

__version__ = "0.1.0"

# Names that pull in torch; imported lazily so `import dov_sig_eeg` stays fast
# and torch-free workflows (denoise/feature extraction) keep working.
_TORCH_EXPORTS = {
    "BioMultimodalDataset": "models",
    "EEGOnlyNet": "models",
    "MultimodalEpilepsyNet": "models",
    "forward_batch": "training",
    "resolve_device": "training",
    "set_seed": "training",
    "train_model": "training",
    "evaluate_scores": "training",
    "run_pipeline": "pipeline",
}


def __getattr__(name):
    if name in _TORCH_EXPORTS:
        module = importlib.import_module(f".{_TORCH_EXPORTS[name]}", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_TORCH_EXPORTS))


__all__ = [
    "__version__",
    "SignalDataset",
    "load_exam_h5",
    "make_synthetic_dataset",
    "denoise_multimodal_signals",
    "compute_three_stage_biomarkers",
    "build_ecg_features_and_2ch",
    "extract_spectral_spatial_features",
    "select_event_windows",
    "grouped_train_test_split",
    "fit_standardizer",
    "apply_standardizer",
    "plot_eeg_time_domain",
    "plot_eeg_psd",
    "plot_confusion_matrices",
    "plot_three_stages",
    "plot_model_metrics",
    "plot_roc",
    *_TORCH_EXPORTS.keys(),
]
