"""Chỉ số đánh giá đa nhãn và thuật toán tìm ngưỡng quyết định tối ưu theo từng nhãn."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, hamming_loss


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    """Tập chỉ số đánh giá đa nhãn chuẩn."""

    macro_f1: float
    micro_f1: float
    macro_ap: float
    subset_accuracy: float
    hamming_loss: float
    per_label_f1: dict[str, float]

    def summary_dict(self) -> dict[str, float]:
        return {
            "macro_f1": round(self.macro_f1, 4),
            "micro_f1": round(self.micro_f1, 4),
            "macro_ap": round(self.macro_ap, 4),
            "subset_accuracy": round(self.subset_accuracy, 4),
            "hamming_loss": round(self.hamming_loss, 4),
        }


def _compute_macro_ap(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> float:
    ap_scores: list[float] = []
    for col in range(y_true.shape[1]):
        if y_true[:, col].sum() > 0:
            ap_scores.append(float(average_precision_score(y_true[:, col], y_prob[:, col])))
    return float(np.mean(ap_scores)) if ap_scores else 0.0


def _binary_f1(y_true_col: NDArray[np.int32], y_pred_col: NDArray[np.int32]) -> float:
    tp = float(np.sum((y_true_col == 1) & (y_pred_col == 1)))
    fp = float(np.sum((y_true_col == 0) & (y_pred_col == 1)))
    fn = float(np.sum((y_true_col == 1) & (y_pred_col == 0)))
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0.0 else 0.0


def evaluate_predictions(
    y_true: NDArray[np.float64],
    y_prob: NDArray[np.float64],
    thresholds: dict[str, float],
    label_ids: tuple[str, ...],
) -> EvalMetrics:
    """Tính toán Macro/Micro-F1, mAP, Subset Accuracy và Hamming Loss."""
    thresh_vec = np.array([thresholds.get(lid, 0.5) for lid in label_ids], dtype=np.float64)
    y_pred = (y_prob >= thresh_vec[None, :]).astype(np.int32)
    y_true_int = y_true.astype(np.int32)

    per_scores = [_binary_f1(y_true_int[:, col], y_pred[:, col]) for col in range(len(label_ids))]
    macro_f1 = float(np.mean(per_scores)) if per_scores else 0.0
    micro_f1 = _binary_f1(y_true_int.ravel(), y_pred.ravel())
    per_label_f1 = {lid: round(score, 4) for lid, score in zip(label_ids, per_scores, strict=True)}
    subset_acc = float(np.all(y_true_int == y_pred, axis=1).mean())
    h_loss = float(hamming_loss(y_true_int, y_pred))
    macro_ap = _compute_macro_ap(y_true, y_prob)

    return EvalMetrics(
        macro_f1=macro_f1,
        micro_f1=micro_f1,
        macro_ap=macro_ap,
        subset_accuracy=subset_acc,
        hamming_loss=h_loss,
        per_label_f1=per_label_f1,
    )


def tune_thresholds(
    y_true: NDArray[np.float64],
    y_prob: NDArray[np.float64],
    label_ids: tuple[str, ...],
    *,
    min_threshold: float = 0.25,
    max_threshold: float = 0.68,
) -> dict[str, float]:
    """Dò lưới [min_threshold..max_threshold] trên tập validation để tránh threshold shift."""
    grid = np.linspace(min_threshold, max_threshold, num=25)
    tuned: dict[str, float] = {}
    y_true_int = y_true.astype(np.int32)

    for col, lid in enumerate(label_ids):
        col_true = y_true_int[:, col]
        col_prob = y_prob[:, col]
        if col_true.sum() == 0:
            # Không có mẫu dương trong val: đặt ngưỡng trên bách phân vị 90% của mẫu âm để tránh FP
            safe_th = min(max_threshold, max(0.50, float(np.quantile(col_prob, 0.90)) + 0.05))
            tuned[lid] = round(safe_th, 4)
            continue
        best_th = 0.50
        best_f1 = -1.0
        for cand in grid:
            col_pred = (col_prob >= cand).astype(np.int32)
            score = _binary_f1(col_true, col_pred)
            if score > best_f1:
                best_f1 = score
                best_th = float(cand)
        tuned[lid] = round(best_th, 4)
    return tuned
