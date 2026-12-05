"""Shared fold scores for Fig. 7 and the readout–masking rank comparison."""
from __future__ import annotations

import numpy as np


def validate_centered_readout(folds: np.ndarray) -> None:
    if folds.ndim != 2 or folds.shape[0] == 0 or folds.shape[1] < 2:
        raise ValueError("Recovery readout must contain at least one fold and two ROIs.")
    if not np.allclose(folds.mean(axis=1), 0.0, atol=1e-6):
        raise ValueError("Recovery readout must be centered across ROIs in each fold (Sec. 2.8).")


def recovery_readout_folds(summary: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned recovery readout and masking scores as folds by ROIs."""
    by_fold = summary["per_fold"]
    recovery = by_fold["readout_by_state"]["recovery"]
    if any(fold is None for fold in recovery):
        raise ValueError("Fig. 7 requires recovery-labelled windows in each included fold.")
    readout = np.asarray(recovery, dtype=float)
    masking = np.asarray(by_fold["mask_recovery_f1_drop_pp"], dtype=float)
    validate_centered_readout(readout)
    if masking.shape != readout.shape or not np.isfinite(masking).all():
        raise ValueError("ROI masking scores must cover the same folds and ROIs as the recovery readout.")
    return readout, masking
