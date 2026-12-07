import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@torch.inference_mode()
def evaluate(model, loader, device, details=False):
    model.eval()
    n = 0
    hits = 0
    hits5 = 0
    loss = 0.0
    conf = torch.zeros(100, 100, dtype=torch.long)
    probs = []
    rights = []

    for x, y in loader:
        x, y = (x.to(device), y.to(device))
        logits = model(x)
        p = logits.argmax(1)
        n += len(y)
        hits += (p == y).sum().item()
        hits5 += (logits.topk(5, 1).indices == y[:, None]).any(1).sum().item()
        loss += F.cross_entropy(logits, y, reduction='sum').item()
        if details:
            conf += torch.bincount((100 * y + p).cpu(), minlength=10000).reshape(100, 100)
            probs.append(logits.softmax(1).max(1).values.cpu())
            rights.append((p == y).cpu())

    result = {'top1': 100 * hits / n, 'top5': 100 * hits5 / n, 'loss': loss / n}

    if details:
        c, r = (torch.cat(probs), torch.cat(rights))
        ece = 0.0
        for i in range(15):
            mask = (c >= i / 15) & (c <= (i + 1) / 15 if i == 14 else c < (i + 1) / 15)
            if mask.any():
                ece += mask.float().mean().item() * abs(c[mask].mean().item() - r[mask].float().mean().item())
        result['ece'] = ece
        return (result, conf.numpy())

    return result


@torch.inference_mode()
def profile(model, device, repeats=30):
    model.eval()
    macs = 0
    hooks = []

    def count(m, inp, out):
        nonlocal macs
        if isinstance(m, nn.Conv2d):
            macs += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            macs += out.numel() * m.in_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(count))
    x = torch.randn(1, 3, 32, 32, device=device)
    model(x)
    for h in hooks:
        h.remove()

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def bench(batch):
        x = torch.randn(batch, 3, 32, 32, device=device)
        for _ in range(5):
            model(x)
        sync()
        ts = []
        for _ in range(repeats):
            sync()
            start = time.perf_counter()
            model(x)
            sync()
            ts.append(time.perf_counter() - start)
        return float(np.median(ts))

    single = bench(1)
    multi = bench(32)
    return {'params': sum((p.numel() for p in model.parameters())),
            'macs': macs,
            'flops_conv_linear': 2 * macs,
            'latency_ms_b1': 1000 * single,
            'throughput_b32_ips': 32 / multi}
