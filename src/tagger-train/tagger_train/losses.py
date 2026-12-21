"""Hàm mất mát Asymmetric Loss (ASL) cho bài toán phân loại đa nhãn mất cân bằng."""

import torch
from torch import Tensor, nn


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss (Ridnik et al., ICCV 2021) tính ở float32 để an toàn tuyệt đối với AMP."""

    def __init__(
        self,
        *,
        gamma_neg: float = 2.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # Ép sang float32 tránh underflow log() khi chạy autocast float16 trên GPU T4
        logits_f = logits.float()
        targets_f = targets.float()

        probs = torch.sigmoid(logits_f)
        xs_pos = probs
        xs_neg = 1.0 - probs

        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets_f * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets_f) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            with torch.no_grad():
                pt = xs_pos * targets_f + xs_neg * (1.0 - targets_f)
                gamma = self.gamma_pos * targets_f + self.gamma_neg * (1.0 - targets_f)
                asymmetric_w = torch.pow(1.0 - pt, gamma)
            loss = loss * asymmetric_w

        return -loss.mean()


class MultiLabelDistillationLoss(nn.Module):
    """Kết hợp Hard Loss (ASL/BCE) và Soft Bernoulli-KL Divergence ở float32."""

    def __init__(
        self,
        hard_criterion: nn.Module,
        *,
        alpha: float = 0.25,
        temperature: float = 1.5,
        scale_by_temp_sq: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha phải nằm trong [0.0, 1.0] (nhận {alpha}).")
        if temperature <= 0.0:
            raise ValueError(f"temperature phải > 0.0 (nhận {temperature}).")
        self.hard_criterion = hard_criterion
        self.alpha = alpha
        self.temperature = temperature
        self.scale_by_temp_sq = scale_by_temp_sq

    def forward(
        self,
        student_logits: Tensor,
        targets: Tensor,
        teacher_logits: Tensor,
    ) -> Tensor:
        s_f = student_logits.float()
        y_f = targets.float()
        hard = self.hard_criterion(s_f, y_f)
        if self.alpha <= 0.0:
            return hard

        t_f = teacher_logits.detach().float()
        p_t = torch.sigmoid(t_f / self.temperature)
        bce_soft = nn.functional.binary_cross_entropy_with_logits(
            s_f / self.temperature,
            p_t,
            reduction="mean",
        )
        p_t_clamped = p_t.clamp(min=1e-6, max=1.0 - 1e-6)
        entropy_t = -(
            p_t_clamped * torch.log(p_t_clamped)
            + (1.0 - p_t_clamped) * torch.log(1.0 - p_t_clamped)
        ).mean()
        kl_div = (bce_soft - entropy_t).clamp(min=0.0)
        soft = kl_div * (self.temperature**2) if self.scale_by_temp_sq else kl_div
        if self.alpha >= 1.0:
            return soft
        return (1.0 - self.alpha) * hard + self.alpha * soft
