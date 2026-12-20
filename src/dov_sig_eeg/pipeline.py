"""End-to-end analysis pipeline.

:func:`run_pipeline` chains every stage of the original notebook:

1. load (or accept) a :class:`~dov_sig_eeg.data.SignalDataset`,
2. zero-phase multimodal denoising,
3. three-stage biomarker statistics,
4. leakage-free event-block split + 154-dim spectral-spatial features,
5. train the EEG-only baseline and the multimodal fusion model,
6. evaluate on the held-out fold and (optionally) render all figures.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from .config import DEFAULT_SEED, DEFAULT_TARGET_CH, ECG_BAND, EEG_BAND
from .data import SignalDataset, make_synthetic_dataset
from .denoise import denoise_multimodal_signals
from .features import (
    build_ecg_features_and_2ch,
    compute_three_stage_biomarkers,
    extract_spectral_spatial_features,
)
from .models import BioMultimodalDataset, EEGOnlyNet, MultimodalEpilepsyNet
from .splitting import (
    apply_standardizer,
    fit_standardizer,
    grouped_train_test_split,
    select_event_windows,
)
from .training import evaluate_scores, resolve_device, set_seed, train_model


def run_pipeline(
    dataset=None,
    data_path=None,
    synthetic: bool = False,
    out_dir="dov_sig_eeg_outputs",
    epochs: int = 2,
    batch_size: int = 64,
    lr: float = 1e-3,
    n_splits: int = 4,
    device: str = "auto",
    target_ch: str = DEFAULT_TARGET_CH,
    make_figures: bool = True,
    seed: int = DEFAULT_SEED,
    verbose: bool = True,
) -> dict:
    """Run the full multimodal epilepsy analysis and return a result dictionary."""
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)

    # -- 1. data ---------------------------------------------------------------
    if dataset is None:
        if synthetic:
            dataset = make_synthetic_dataset(seed=seed)
        elif data_path is not None:
            from .data import load_exam_h5

            dataset = load_exam_h5(data_path)
        else:
            raise ValueError("Provide one of: dataset=, data_path=, synthetic=True")

    X_eeg, X_ecg, y, patient_id, fs = (
        dataset.X_eeg, dataset.X_ecg, dataset.y, dataset.patient_id, dataset.fs
    )
    ch_names = dataset.ch_names
    if verbose:
        dev_name = "CPU"
        try:
            import torch

            if dev.type == "cuda":
                dev_name = torch.cuda.get_device_name(0)
        except Exception:
            pass
        print(f"Device: {dev_name}")
        print(f"Loaded | X_eeg: {X_eeg.shape} | X_ecg: {X_ecg.shape} | fs: {fs} Hz")
        print(f"Subjects: {np.unique(patient_id).tolist()} | class counts: {np.bincount(y).tolist()}")

    # -- 2. denoising ------------------------------------------------------------
    t0 = time.time()
    X_eeg_clean, X_ecg_clean = denoise_multimodal_signals(
        X_eeg, X_ecg, EEG_BAND, ECG_BAND, fs=fs
    )
    if verbose:
        print(f"Denoising done in {time.time() - t0:.2f} s")

    # -- 3. biomarkers -----------------------------------------------------------
    bio_stats = compute_three_stage_biomarkers(X_eeg_clean, X_ecg_clean, y, ch_names, target_ch, fs=fs)
    if verbose:
        print("Three-stage biomarkers:")
        print(json.dumps(bio_stats, indent=2))
    (out_dir / "biomarkers.json").write_text(json.dumps(bio_stats, indent=2), encoding="utf-8")

    # -- 4. leakage-free split + features ----------------------------------------
    sel_idx, groups_arr, n_groups = select_event_windows(y, patient_id)
    X_eeg_bin = (X_eeg_clean[sel_idx] * 1e6 / 50.0).astype(np.float32)  # real uV magnitude
    X_ecg_2ch_bin, X_card_bin = build_ecg_features_and_2ch(X_ecg_clean[sel_idx], fs=fs)
    X_spec_bin = extract_spectral_spatial_features(X_eeg_clean[sel_idx], ch_names, fs=fs)
    y_bin = (y[sel_idx] == 2).astype(np.int64)

    train_idx, test_idx = grouped_train_test_split(y_bin, groups_arr, n_splits=n_splits, seed=seed)

    # Standardise with training-fold statistics only.
    spec_mean, spec_std = fit_standardizer(X_spec_bin[train_idx])
    X_spec_norm = apply_standardizer(X_spec_bin, spec_mean, spec_std)
    card_mean, card_std = fit_standardizer(X_card_bin[train_idx])
    X_card_norm = apply_standardizer(X_card_bin, card_mean, card_std)

    train_set = BioMultimodalDataset(
        X_eeg_bin[train_idx], X_ecg_2ch_bin[train_idx], X_spec_norm[train_idx],
        X_card_norm[train_idx], y_bin[train_idx], is_train=True,
    )
    test_set = BioMultimodalDataset(
        X_eeg_bin[test_idx], X_ecg_2ch_bin[test_idx], X_spec_norm[test_idx],
        X_card_norm[test_idx], y_bin[test_idx], is_train=False,
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    counts = np.bincount(y_bin[train_idx], minlength=2).astype(np.float32)
    class_weights = (counts.sum() / (2.0 * np.maximum(counts, 1.0))).tolist()

    if verbose:
        print("\n[Independent-event split: zero overlap & zero event leakage]")
        print(f"Event blocks: {n_groups} "
              f"(train {len(np.unique(groups_arr[train_idx]))} / test {len(np.unique(groups_arr[test_idx]))})")
        print(f"Train: {len(y_bin[train_idx])} {np.bincount(y_bin[train_idx]).tolist()} | "
              f"Test: {len(y_bin[test_idx])} {np.bincount(y_bin[test_idx]).tolist()}")

    # -- 5. training ---------------------------------------------------------------
    set_seed(seed)  # fresh weight init per run
    models = {"EEG": EEGOnlyNet(eeg_ch=X_eeg_bin.shape[1], spec_dim=X_spec_bin.shape[1]),
              "EEG+ECG": MultimodalEpilepsyNet(eeg_ch=X_eeg_bin.shape[1], spec_dim=X_spec_bin.shape[1])}
    scores = {
        name: train_model(model, train_set, test_loader, device=dev, epochs=epochs,
                          batch_size=batch_size, lr=lr, class_weights=class_weights,
                          seed=seed, verbose=verbose)
        for name, model in models.items()
    }

    # -- 6. evaluation + figures ---------------------------------------------------
    metrics = {}
    predictions = {}
    for name, score in scores.items():
        m = evaluate_scores(y_bin[test_idx], score)
        metrics[name] = {k: v for k, v in m.items() if k != "predictions"}
        predictions[name] = m["predictions"]

    if verbose:
        print(f"\n{'Model':<10} {'ROC-AUC':>10} {'Bal.Acc':>10} {'Recall(1)':>10}")
        for name, m in metrics.items():
            print(f"{name:<10} {m['roc_auc']:>10.3f} {m['balanced_accuracy']:>10.3f} {m['recall_ictal']:>10.3f}")

    figures = []
    if make_figures:
        figures += _render_figures(X_eeg, X_eeg_clean, y, patient_id, ch_names,
                                   target_ch, fs, bio_stats, scores, predictions,
                                   y_bin[test_idx], out_dir, verbose)

    return {
        "dataset": dataset,
        "denoised": (X_eeg_clean, X_ecg_clean),
        "bio_stats": bio_stats,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "y_test": y_bin[test_idx],
        "models": models,
        "scores": scores,
        "predictions": predictions,
        "metrics": metrics,
        "figures": [str(p) for p in figures],
        "out_dir": str(out_dir),
        "device": str(dev),
    }


def _render_figures(X_eeg, X_eeg_clean, y, patient_id, ch_names, target_ch, fs,
                    bio_stats, scores, predictions, y_test, out_dir, verbose):
    from .plots import (
        plot_confusion_matrices,
        plot_eeg_psd,
        plot_eeg_time_domain,
        plot_model_metrics,
        plot_roc,
        plot_three_stages,
    )

    figures = []
    ictal_rows = np.where((patient_id == 0) & (y == 2))[0]
    if len(ictal_rows) == 0:
        ictal_rows = np.where(y == 2)[0]
    sample_idx = int(ictal_rows[0])
    ch_idx = ch_names.index(target_ch)

    figures += plot_eeg_time_domain(X_eeg, X_eeg_clean, sample_idx, ch_idx, target_ch, fs, out_dir)
    notch_db, fig_paths = plot_eeg_psd(X_eeg, X_eeg_clean, sample_idx, ch_idx, target_ch, fs, out_dir)
    figures += fig_paths
    if verbose:
        print(f"PSD drop at 50 Hz: {notch_db:.1f} dB")

    figures.append(plot_three_stages(bio_stats, out_dir))
    figures.append(plot_confusion_matrices(predictions, y_test, out_dir))
    figures.append(plot_model_metrics(scores, predictions, y_test, out_dir))
    figures.append(plot_roc(scores, y_test, out_dir))
    return figures


__all__ = ["run_pipeline"]
