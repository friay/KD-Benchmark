import torch
from torch import nn
import torch.nn.functional as F

from .base import Distiller, SoftDistiller, warmup
from .response import kd


def at(s, t):
    def att(x):
        return F.normalize(x.square().mean(1).flatten(1), dim=1)
    return F.mse_loss(att(s), att(t))


def nst(s, t):
    a, b = (F.normalize(s.flatten(2), dim=2), F.normalize(t.flatten(2), dim=2))
    return ((a @ a.transpose(1, 2)).square().mean()
            + (b @ b.transpose(1, 2)).square().mean()
            - 2 * (a @ b.transpose(1, 2)).square().mean())


def reg(c, out=None, relu=False):
    layers = [nn.Conv2d(c, out or c, 1, bias=False), nn.BatchNorm2d(out or c)]
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def hcl(x, y):
    loss = F.mse_loss(x, y)
    norm = 1.0
    w = 1.0
    for k in (4, 2, 1):
        if k >= x.size(-1):
            continue
        w /= 2
        norm += w
        loss = loss + w * F.mse_loss(F.adaptive_avg_pool2d(x, k), F.adaptive_avg_pool2d(y, k))
    return loss / norm


class Review(nn.Module):
    def __init__(self):
        super().__init__()
        cs = (64, 64, 32, 16)
        mid = 64
        self.inp = nn.ModuleList([reg(c, mid) for c in cs])
        self.out = nn.ModuleList([nn.Sequential(nn.Conv2d(mid, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)) for c in cs])
        self.gate = nn.ModuleList([nn.Conv2d(mid * 2, 2, 1) for _ in cs[1:]])

    def forward(self, s, t):
        sf = [s['vec'][:, :, None, None]] + s['pre'][::-1]
        tf = [t['vec'][:, :, None, None]] + t['maps'][::-1]
        prev = None
        loss = 0
        for i, (x, y) in enumerate(zip(sf, tf)):
            x = self.inp[i](x)
            if prev is not None:
                p = F.interpolate(prev, size=x.shape[-2:], mode='nearest')
                g = self.gate[i - 1](torch.cat([x, p], 1)).sigmoid()
                x = x * g[:, :1] + p * g[:, 1:]
            prev = x
            loss = loss + hcl(self.out[i](x), y)
        return loss


class FitNet(SoftDistiller):
    hint_epochs = 20

    def __init__(self, student, teacher, config):
        super().__init__(student, teacher, config)
        self.regressor = reg(32, relu=True)

    def objective(self, s, t, sf, tf, labels, ce, epoch, hint):
        if hint:
            loss = F.mse_loss(self.regressor(sf['maps'][1]), tf['maps'][1])
            return s, loss, ce.detach(), loss
        loss = kd(s, t, self.config.temperature)
        alpha = self.config.alpha
        return s, (1 - alpha) * ce + alpha * loss, ce, loss


class AT(Distiller):
    default_weight = 1000.0

    def distill(self, s, t, sf, tf, labels, epoch):
        return sum(at(x, y) for x, y in zip(sf['maps'], tf['maps']))


class NST(Distiller):
    default_weight = 50.0

    def distill(self, s, t, sf, tf, labels, epoch):
        return sum(nst(x, y) for x, y in zip(sf['maps'], tf['maps']))


class ReviewKD(Distiller):
    def __init__(self, student, teacher, config):
        super().__init__(student, teacher, config)
        self.review = Review()

    def distill(self, s, t, sf, tf, labels, epoch):
        return warmup(epoch) * self.review(sf, tf)
