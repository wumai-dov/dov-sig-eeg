"""Training loop and evaluation utilities."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    balanced_accuracy_score,
    recall_score,
    roc_auc_score,
)

from .config import DEFAULT_SEED
from .models import EEGOnlyNet


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def forward_batch(model, batch, device):
    """Move a batch to ``device`` and dispatch per model type; returns logits/labels."""
    eeg, ecg, spec, card, labels = [x.to(device) for x in batch]
    if isinstance(model, EEGOnlyNet):
        logits = model(eeg, spec)
    else:
        logits = model(eeg, ecg, spec, card)
    return logits, labels


def train_model(
    model,
    train_set,
    test_loader,
    device=None,
    epochs: int = 2,
    batch_size: int = 64,
    lr: float = 1e-3,
    class_weights=None,
    seed: int = DEFAULT_SEED,
    verbose: bool = True,
):
    """Train ``model`` and return held-out positive-class probabilities.

    Weights are re-initialised implicitly by passing a freshly constructed
    model; seeding keeps runs reproducible.
    """
    device = device or resolve_device("auto")
    set_seed(seed)
    loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    if class_weights is not None:
        class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()  # enables dropout and BatchNorm stat updates
        losses = []
        for batch in loader:
            logits, labels = forward_batch(model, batch, device)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if verbose:
            print(f"{model.__class__.__name__}  epoch {epoch + 1}  mean batch loss {np.mean(losses):.4f}")

    model.eval()
    scores = []
    with torch.no_grad():  # saves inference memory
        for batch in test_loader:
            logits, _ = forward_batch(model, batch, device)
            # softmax column 1 = ictal probability, used for ROC/AUC.
            scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    return np.asarray(scores)


def evaluate_scores(y_true, scores, threshold: float = 0.5) -> dict:
    """Compute ROC-AUC / balanced accuracy / ictal recall / confusion matrix."""
    y_true = np.asarray(y_true)
    assert scores.shape == y_true.shape and np.isfinite(scores).all()
    pred = (scores >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "recall_ictal": float(recall_score(y_true, pred, pos_label=1)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        "predictions": pred,
    }


__all__ = ["resolve_device", "set_seed", "forward_batch", "train_model", "evaluate_scores"]
