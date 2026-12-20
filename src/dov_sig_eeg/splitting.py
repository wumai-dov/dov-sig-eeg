"""Leakage-free train/test construction.

Windows are grouped into *independent event blocks* (per patient: interictal
record blocks and down-sampled ictal events), a 2-window (>= 4-8 s) buffer is
trimmed from each block edge, and :class:`StratifiedGroupKFold` guarantees a
whole block never spans both sides of the split.  Feature standardisation is
fit on the training fold only.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def select_event_windows(
    y: np.ndarray, patient_id: np.ndarray, min_block: int = 6
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pick windows for the binary task and assign each an event-block id.

    Returns ``(sel_idx, groups_arr, n_groups)``.  Original label 2 (ictal) is
    the positive class; label 1 (pre-ictal) windows are deliberately excluded.
    """
    selected_indices: list[int] = []
    event_groups: list[int] = []
    group_counter = 0

    for pid in np.unique(patient_id):
        # Interictal windows (y==0, already 4 s non-overlapping) -> 4 blocks.
        idx_norm = np.where((patient_id == pid) & (y == 0))[0]
        for blk in np.array_split(idx_norm, 4):
            if len(blk) > min_block:
                clean_blk = blk[2:-2]  # drop 2 windows (8 s isolation band) at each edge
                selected_indices.extend(clean_blk)
                event_groups.extend([group_counter] * len(clean_blk))
                group_counter += 1

        # Ictal windows (y==2, 0.5 s step) -> down-sample x4 (2.0 s spacing) -> 4 event blocks.
        idx_ictal = np.where((patient_id == pid) & (y == 2))[0][::4]
        for blk in np.array_split(idx_ictal, 4):
            if len(blk) > min_block:
                clean_blk = blk[2:-2]
                selected_indices.extend(clean_blk)
                event_groups.extend([group_counter] * len(clean_blk))
                group_counter += 1

    sel_idx = np.asarray(selected_indices, dtype=np.int64)
    groups_arr = np.asarray(event_groups, dtype=np.int64)
    return sel_idx, groups_arr, group_counter


def grouped_train_test_split(
    y_bin: np.ndarray, groups: np.ndarray, n_splits: int = 4, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified group split; asserts zero event-block leakage."""
    # The notebook uses the first fold with groups in their original order.
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    train_idx, test_idx = next(sgkf.split(np.zeros_like(y_bin), y_bin, groups=groups))
    if len(np.intersect1d(groups[train_idx], groups[test_idx])) != 0:
        raise AssertionError("Event-block leakage detected across the split!")
    return train_idx, test_idx


def fit_standardizer(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise mean/std estimated on the training fold only."""
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


__all__ = [
    "select_event_windows",
    "grouped_train_test_split",
    "fit_standardizer",
    "apply_standardizer",
]
