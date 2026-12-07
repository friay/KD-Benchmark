import torch
import torch.nn.functional as F

from .base import Distiller


def sp(s, t):
    def gram(x):
        x = x.flatten(1)
        return F.normalize(x @ x.T, dim=1)
    return F.mse_loss(gram(s), gram(t))


class SP(Distiller):
    default_weight = 3000.0

    def distill(self, s, t, sf, tf, labels, epoch):
        return sum(sp(x, y) for x, y in zip(sf['maps'], tf['maps']))


def rkd(s, t, dw=25, aw=50):
    def distance(x):
        d = torch.cdist(x, x)
        valid = ~torch.eye(len(x), device=x.device, dtype=torch.bool)
        return d / d[valid].mean().clamp_min(1e-08)

    def angle(x):
        d = F.normalize(x[:, None, :] - x[None, :, :], dim=-1)
        return d @ d.transpose(1, 2)
    return dw * F.smooth_l1_loss(distance(s), distance(t)) + aw * F.smooth_l1_loss(angle(s), angle(t))


class RKD(Distiller):
    def distill(self, s, t, sf, tf, labels, epoch):
        return rkd(sf['vec'], tf['vec'])


def dist(s, t, T=4, beta=1, gamma=1):
    def corr(a, b):
        a = a - a.mean(-1, keepdim=True)
        b = b - b.mean(-1, keepdim=True)
        return 1 - F.cosine_similarity(a, b, dim=-1, eps=1e-08).mean()
    a, b = ((s / T).softmax(-1), (t / T).softmax(-1))
    return T * T * (beta * corr(a, b) + gamma * corr(a.T, b.T))


class DIST(Distiller):
    def distill(self, s, t, sf, tf, labels, epoch):
        return dist(s, t, self.config.temperature, beta=2, gamma=2)
