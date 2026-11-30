from __future__ import annotations

import numpy as np


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    pred = pred.reshape(-1).astype(np.int64)
    target = target.reshape(-1).astype(np.int64)
    valid = (target >= 0) & (target < num_classes)
    bins = num_classes * target[valid] + pred[valid]
    return np.bincount(bins, minlength=num_classes**2).reshape(num_classes, num_classes)


def summarize_confusion(matrix: np.ndarray) -> dict[str, float | list[float]]:
    diagonal = np.diag(matrix).astype(np.float64)
    row_sum = matrix.sum(axis=1).astype(np.float64)
    col_sum = matrix.sum(axis=0).astype(np.float64)
    total = matrix.sum()
    union = row_sum + col_sum - diagonal
    iou = np.divide(diagonal, union, out=np.zeros_like(diagonal), where=union > 0)
    accuracy = float(diagonal.sum() / total) if total > 0 else 0.0
    mean_iou = float(np.mean(iou[union > 0])) if np.any(union > 0) else 0.0
    return {"accuracy": accuracy, "mean_iou": mean_iou, "iou": iou.tolist()}
