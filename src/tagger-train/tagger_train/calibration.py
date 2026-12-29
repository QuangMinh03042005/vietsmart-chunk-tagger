"""Hiệu chuẩn xác suất hậu kiểm (Post-hoc Temperature Scaling), ECE và Brier Score."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tagger_infer.artifact import CALIBRATION_FILE


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Kết quả hiệu chuẩn Temperature Scaling trên tập validation."""

    temperature: float
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    nll_before: float
    nll_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "temperature_scaling",
            "temperature": round(self.temperature, 4),
            "ece_before": round(self.ece_before, 4),
            "ece_after": round(self.ece_after, 4),
            "brier_before": round(self.brier_before, 4),
            "brier_after": round(self.brier_after, 4),
            "nll_before": round(self.nll_before, 4),
            "nll_after": round(self.nll_after, 4),
        }


def sigmoid_np(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Hàm sigmoid ổn định số học bằng NumPy."""
    clipped = np.clip(logits, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def compute_brier_score(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> float:
    """Brier Score trung bình trên toàn bộ ma trận đa nhãn (càng thấp càng tốt)."""
    return float(np.mean((y_prob - y_true) ** 2))


def compute_nll(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> float:
    """Negative Log-Likelihood (Binary Cross-Entropy) trung bình trên ma trận đa nhãn."""
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def compute_ece(
    y_true: NDArray[np.float64],
    y_prob: NDArray[np.float64],
    *,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) đa nhãn tính trên các bin đều [0, 1]."""
    probs = y_prob.ravel()
    targets = y_true.ravel()
    if probs.size == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(probs.size)
    for idx in range(n_bins):
        low = edges[idx]
        high = edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(probs[mask]))
        avg_acc = float(np.mean(targets[mask]))
        ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature_scaling(
    val_logits: NDArray[np.float64],
    val_true: NDArray[np.float64],
    *,
    t_min: float = 0.5,
    t_max: float = 5.0,
) -> CalibrationReport:
    """Tìm nhiệt độ T_cal tối ưu NLL trên tập val bằng grid thô + golden-section search."""
    logits_f = val_logits.astype(np.float64, copy=False)
    targets_f = val_true.astype(np.float64, copy=False)

    prob_before = sigmoid_np(logits_f)
    ece_before = compute_ece(targets_f, prob_before)
    brier_before = compute_brier_score(targets_f, prob_before)
    nll_before = compute_nll(targets_f, prob_before)

    def _loss_at(temp: float) -> float:
        return compute_nll(targets_f, sigmoid_np(logits_f / temp))

    # Bước 1: dò lưới thô trên thang log để xác định khoảng chứa cực tiểu toàn cục
    coarse_grid = np.geomspace(t_min, t_max, num=40)
    losses = [_loss_at(float(t)) for t in coarse_grid]
    best_idx = int(np.argmin(losses))
    left = float(coarse_grid[max(0, best_idx - 1)])
    right = float(coarse_grid[min(len(coarse_grid) - 1, best_idx + 1)])

    # Bước 2: tinh chỉnh bằng golden-section search
    phi = (5.0**0.5 - 1.0) / 2.0
    c = right - phi * (right - left)
    d = left + phi * (right - left)
    fc = _loss_at(c)
    fd = _loss_at(d)
    for _ in range(25):
        if fc < fd:
            right = d
            d = c
            fd = fc
            c = right - phi * (right - left)
            fc = _loss_at(c)
        else:
            left = c
            c = d
            fc = fd
            d = left + phi * (right - left)
            fd = _loss_at(d)

    best_t = float((left + right) / 2.0)
    prob_after = sigmoid_np(logits_f / best_t)
    return CalibrationReport(
        temperature=best_t,
        ece_before=ece_before,
        ece_after=compute_ece(targets_f, prob_after),
        brier_before=brier_before,
        brier_after=compute_brier_score(targets_f, prob_after),
        nll_before=nll_before,
        nll_after=compute_nll(targets_f, prob_after),
    )


def save_calibration(artifact_dir: Path, report: CalibrationReport) -> Path:
    """Lưu calibration.json vào thư mục artifact."""
    out_path = artifact_dir / CALIBRATION_FILE
    out_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path
