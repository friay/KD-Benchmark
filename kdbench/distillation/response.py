import math
import torch
import torch.nn.functional as F
from torch import nn

from .base import Distiller, SoftDistiller, warmup


def kd(s, t, T=4, reduce=True):
    ls = F.log_softmax(s / T, dim=-1)
    lt = F.log_softmax(t / T, dim=-1)
    v = (lt.exp() * (lt - ls)).sum(-1) * T ** 2
    return v.mean() if reduce else v


def standard(z):
    return (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-07)


def mask_for(z, y):
    return F.one_hot(y, z.size(-1)).bool()


def group_prob(z, mask, T):
    p = (z / T).softmax(-1)
    return torch.stack(((p * mask).sum(-1), (p * ~mask).sum(-1)), dim=-1)


def binary_kl(s, t, ms, mt, T):
    return F.kl_div(group_prob(s, ms, T).clamp_min(1e-12).log(), group_prob(t, mt, T), reduction='none').sum(-1) * T ** 2


def conditional(s, t, keep, T):
    a = (s / T).masked_fill(~keep, -100000000.0)
    b = (t / T).masked_fill(~keep, -100000000.0)
    return F.kl_div(a.log_softmax(-1), b.softmax(-1), reduction='none').sum(-1) * T ** 2 * keep.any(-1)


def dkd(s, t, y, T, a=1, b=8, reduce=True):  # TCKD + NCKD
    m = mask_for(s, y)
    loss = a * binary_kl(s, t, m, m, T) + b * conditional(s, t, ~m, T)
    return loss.mean() if reduce else loss


class GlobalTemperature(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(()))

    def forward(self, progress):
        strength = (1 - math.cos(math.pi * progress)) / 2
        u = self.raw.detach() - strength * (self.raw - self.raw.detach())
        return 1 + 9 * u.sigmoid()


def rld(s, t, y, T, a, b, confidence_T=4):
    m = mask_for(s, y)
    top = mask_for(t, t.argmax(-1))
    keep = t < t.gather(1, y[:, None])
    return (a * binary_kl(s, t, m, top, confidence_T) + b * conditional(s, t, keep, T)).mean()


def gdkd(s, t, T, k=5, weights=(1, 1, 8)):
    m = torch.zeros_like(t, dtype=torch.bool).scatter_(1, t.topk(k, dim=1).indices, True)
    a, b, c = weights
    return (a * binary_kl(s, t, m, m, T) + b * conditional(s, t, m, T) + c * conditional(s, t, ~m, T)).mean()


class KD(SoftDistiller):
    def distill(self, s, t, sf, tf, labels, epoch):
        return kd(s, t, self.config.temperature)


class DKD(Distiller):
    def distill(self, s, t, sf, tf, labels, epoch):
        return warmup(epoch) * dkd(s, t, labels, self.config.temperature, b=2.0)


class CTKD(SoftDistiller):
    def __init__(self, student, teacher, config):
        super().__init__(student, teacher, config)
        self.temperature = GlobalTemperature()

    def distill(self, s, t, sf, tf, labels, epoch):
        temperature = self.temperature(min(1.0, epoch / self.config.epochs))
        return kd(s, t, temperature)


class LSKD(Distiller):
    default_weight = 9.0

    def objective(self, s, t, sf, tf, labels, ce, epoch, hint):
        loss = kd(standard(s), standard(t), self.config.temperature)
        return s, .1 * ce + self.weight * loss, ce, loss


class RLD(Distiller):
    def distill(self, s, t, sf, tf, labels, epoch):
        return warmup(epoch) * rld(s, t, labels, self.config.temperature, 1, 8)


class GDKD(Distiller):
    def distill(self, s, t, sf, tf, labels, epoch):
        return warmup(epoch) * gdkd(s, t, self.config.temperature, weights=(1, 1, 1))
