from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DistillConfig:
    temperature: float = 4.0
    alpha: float = 0.5
    weight: float | None = None
    epochs: int = 240


class Distiller(nn.Module):
    default_weight = 1.0
    hint_epochs = 0  # FitNet

    def __init__(self, student, teacher, config):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.config = config
        if teacher is not None:
            teacher.requires_grad_(False)
            teacher.eval()

    @property
    def weight(self):
        return self.default_weight if self.config.weight is None else self.config.weight

    def train(self, mode=True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def deploy(self):
        return self.student

    # logits, total_loss, ce_loss, kd_loss
    def forward(self, images, labels, epoch, hint=False):
        logits, features = self.student(images, features=True)
        ce = F.cross_entropy(logits, labels)
        if self.teacher is None:
            return logits, ce, ce, ce.new_zeros(())
        with torch.no_grad():
            teacher_logits, teacher_features = self.teacher(images, features=True)
        return self.objective(logits, teacher_logits, features, teacher_features,
                              labels, ce, epoch, hint)

    def objective(self, s, t, sf, tf, labels, ce, epoch, hint):
        loss = self.distill(s, t, sf, tf, labels, epoch)
        return s, ce + self.weight * loss, ce, loss

    def distill(self, s, t, sf, tf, labels, epoch):
        raise NotImplementedError


class Vanilla(Distiller):
    pass


class SoftDistiller(Distiller):
    def objective(self, s, t, sf, tf, labels, ce, epoch, hint):
        loss = self.distill(s, t, sf, tf, labels, epoch)
        alpha = self.config.alpha
        return s, (1 - alpha) * ce + alpha * loss, ce, loss


def warmup(epoch, length=20):
    return min(epoch / length, 1.0)
