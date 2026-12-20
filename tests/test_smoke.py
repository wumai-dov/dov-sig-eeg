"""Smoke tests: full pipeline on a small synthetic dataset (CPU, < 1 min)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import dov_sig_eeg as dse


def _small_dataset():
    # Window counts sized so the event-block selector keeps both classes:
    # per patient: 32 interictal (-> 4 kept blocks), 32 pre-ictal (biomarkers only),
    # 128 ictal (-> [::4] = 32 -> 4 kept blocks).
    return dse.make_synthetic_dataset(n_patients=2, windows_per_stage=32,
                                      ictal_windows=128, seed=7)


def test_public_api_and_version():
    assert dse.__version__
    for name in ["run_pipeline", "load_exam_h5", "denoise_multimodal_signals",
                 "MultimodalEpilepsyNet", "train_model", "evaluate_scores"]:
        assert hasattr(dse, name), name


def test_denoise_and_features():
    data = _small_dataset()
    eeg_c, ecg_c = dse.denoise_multimodal_signals(
        data.X_eeg[:8], data.X_ecg[:8], dse.EEG_BAND, dse.ECG_BAND, fs=data.fs, batch_size=4)
    assert eeg_c.shape == data.X_eeg[:8].shape
    assert np.isfinite(eeg_c).all()

    stats = dse.compute_three_stage_biomarkers(
        eeg_c, ecg_c, data.y[:8], data.ch_names, "T3", fs=data.fs)
    assert stats["target_channel"] == "T3"
    assert {"interictal_theta_power", "ictal_ecg_bpm"} <= set(stats)

    ecg_2ch, hrv = dse.build_ecg_features_and_2ch(ecg_c, fs=data.fs)
    assert ecg_2ch.shape[1] == 2 and hrv.shape == (8, 4)

    spec = dse.extract_spectral_spatial_features(eeg_c, data.ch_names, fs=data.fs)
    assert spec.shape[1] == 154  # 19*6 + 8*5


def test_split_has_no_group_leakage():
    data = _small_dataset()
    sel_idx, groups, n_groups = dse.select_event_windows(data.y, data.patient_id)
    assert n_groups >= 8
    y_bin = (data.y[sel_idx] == 2).astype(int)
    tr, te = dse.grouped_train_test_split(y_bin, groups, n_splits=2, seed=0)
    assert len(np.intersect1d(groups[tr], groups[te])) == 0
    assert set(np.unique(y_bin[tr])) == {0, 1}
    assert set(np.unique(y_bin[te])) == {0, 1}


def test_end_to_end_pipeline(tmp_path: Path):
    result = dse.run_pipeline(
        synthetic=True,
        out_dir=tmp_path / "out",
        epochs=1,
        batch_size=32,
        n_splits=2,
        device="cpu",
        seed=7,
        make_figures=True,
    )
    metrics = result["metrics"]
    assert set(metrics) == {"EEG", "EEG+ECG"}
    for m in metrics.values():
        assert 0.0 <= m["roc_auc"] <= 1.0
        assert 0.0 <= m["balanced_accuracy"] <= 1.0
    assert len(result["scores"]["EEG+ECG"]) == len(result["y_test"])

    names = [Path(p).name for p in result["figures"]]
    assert "fig_8_roc.png" in names and "fig_5_confusion_matrices.png" in names
    for p in result["figures"]:
        assert Path(p).is_file() and Path(p).stat().st_size > 0
    assert (tmp_path / "out" / "biomarkers.json").is_file()
