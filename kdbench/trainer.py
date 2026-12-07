from dataclasses import asdict
from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import random
import time

import numpy as np
import torch

from .data import make_loaders
from .models import ResNet
from .distillation import build_distiller, category, ADAPTED
from .metrics import evaluate, profile


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)


def save_atomic(obj, path):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    os.replace(temp, path)


def json_atomic(obj, path):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def write_history(rows, path):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def load_teacher(path, depth, config, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    expected = (depth, config.seed)
    if (ckpt['depth'], ckpt['seed']) != expected:
        raise ValueError(f'Teacher depth/seed mismatch: {path}')
    model = ResNet(depth).to(device)
    model.load_state_dict(ckpt['model'])
    return model.eval().requires_grad_(False)


def train_epoch(distiller, loader, optimizer, device, epoch, hint):
    distiller.train()
    count = hits = 0
    sums = np.zeros(3)
    start = time.perf_counter()

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, loss, ce, kd = distiller(images, labels, epoch, hint)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
        loss.backward()
        optimizer.step()
        size = labels.size(0)
        count += size
        hits += (logits.argmax(1) == labels).sum().item()
        sums += size * np.array([loss.item(), ce.item(), kd.item()])

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return dict(train_loss=float(sums[0]/count), ce_loss=float(sums[1]/count),
                distill_loss=float(sums[2]/count), train_top1=100*hits/count,
                train_seconds=time.perf_counter()-start)


def training(*, depth, method, config, distill_config, out, role='student',
        teacher_depth=None, teacher_path=None, resume=False):
    out = Path(out)
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed_everything(config.seed)

    if role == 'teacher' and method != 'vanilla':
        raise ValueError('Teacher training must be supervised')
    if method != 'vanilla' and (teacher_path is None or not Path(teacher_path).is_file()):
        raise FileNotFoundError(f'Missing pretrained teacher: {teacher_path}')

    fingerprint = hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest() if teacher_path else None
    settings = dict(training=asdict(config), distillation=asdict(distill_config),
                    role=role, depth=depth, teacher_depth=teacher_depth,
                    teacher_sha256=fingerprint, method=method, resolved_device=str(device))

    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != settings:
            raise ValueError(f'Configuration mismatch in {out}')
        if (out / 'summary.json').exists():
            print(f'Already complete: {out}', flush=True)
            return
        if not resume:
            raise FileExistsError(f'Incomplete run: {out}')

    train, val, test = make_loaders(config.data_dir, config.batch_size, config.workers, config.seed)
    student = ResNet(depth).to(device)
    teacher = load_teacher(Path(teacher_path), teacher_depth, config, device) if teacher_path else None
    distiller = build_distiller(method, student, teacher, distill_config).to(device)
    json_atomic(settings, config_path)

    optimizer = torch.optim.SGD((p for p in distiller.parameters() if p.requires_grad), lr=config.lr, momentum=.9, weight_decay=5e-4)
    hint_epochs = distiller.hint_epochs
    total_epochs = config.epochs + hint_epochs
    start, best, elapsed, peak, history = 1, -1., 0., 0, []

    if resume and (out / 'last.pth').exists():
        state = torch.load(out / 'last.pth', map_location=device, weights_only=True)
        distiller.load_state_dict(state['distiller'])
        optimizer.load_state_dict(state['optimizer'])
        start, best = state['epoch'] + 1, state['best']
        elapsed, peak, history = state['elapsed'], state['peak'], state['history']

    for epoch in range(start, total_epochs + 1):
        epoch_seed = config.seed + epoch * 100003
        seed_everything(epoch_seed)
        train.generator.manual_seed(epoch_seed)
        hint = epoch <= hint_epochs
        current = max(1, epoch - hint_epochs)
        if hint_epochs and epoch == hint_epochs + 1:
            optimizer.state.clear()

        lr = config.lr * .1 ** sum(current > int(config.epochs * fraction)
                                   for fraction in (.625, .75, .875)) if not hint else config.lr

        for group in optimizer.param_groups:
            group['lr'] = lr
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        stats = train_epoch(distiller, train, optimizer, device, current, hint)
        if device.type == 'cuda':
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        elapsed += stats['train_seconds']

        deployed = distiller.deploy()
        validation = evaluate(deployed, val, device)
        history.append(dict(epoch=epoch, phase='hint' if hint else 'train', lr=lr,
                            **stats, val_top1=validation['top1'], val_top5=validation['top5'],
                            val_loss=validation['loss']))
        if not hint and validation['top1'] > best:
            best = validation['top1']
            save_atomic(dict(model=deployed.state_dict(), depth=depth, seed=config.seed,
                            epoch=epoch, val_top1=best), out/'best.pth')
        save_atomic(dict(distiller=distiller.state_dict(), optimizer=optimizer.state_dict(),
                         epoch=epoch, best=best, elapsed=elapsed, peak=peak, history=history), out/'last.pth')
        write_history(history, out/'history.csv')
        print(f'{role} r{depth} {method} | {epoch}/{total_epochs} | '
              f'loss={stats["train_loss"]:.4f} val={validation["top1"]:.2f}%', flush=True)

    ckpt = torch.load(out/'best.pth', map_location=device, weights_only=True)
    student.load_state_dict(ckpt['model'])
    scores, confusion = evaluate(student, test, device, details=True)
    np.save(out/'confusion.npy', confusion)
    complexity = profile(student, device) if config.profile else dict(params=sum(p.numel() for p in student.parameters()))
    summary = dict(role=role, method=method, category=category(method), student=depth,
                   teacher=teacher_depth, seed=config.seed, temperature=distill_config.temperature,
                   alpha=distill_config.alpha, weight=distiller.weight,
                   epochs=config.epochs, hint_epochs=hint_epochs, adapted=method in ADAPTED,
                   best_val_top1=best, best_epoch=ckpt['epoch'], train_seconds=elapsed,
                   peak_cuda_mib=peak/2**20 if device.type == 'cuda' else None,
                   model_file_mib=(out/'best.pth').stat().st_size/2**20,
                   device=str(device), hardware=torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine(),
                   torch=str(torch.__version__), **scores, **complexity)
    json_atomic(summary, out/'summary.json')
    print(f'Test Top-1={scores["top1"]:.2f}% | {out}', flush=True)
