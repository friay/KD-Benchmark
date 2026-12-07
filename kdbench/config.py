from dataclasses import dataclass
from pathlib import Path
import argparse

from .distillation import METHODS, defaults
from .distillation.base import DistillConfig

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = (8, 14, 20, 32, 44, 56, 110)


def depth(value):
    try:
        value = int(str(value).lower().removeprefix('resnet').lstrip('-'))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use a ResNet depth, e.g. resnet110') from exc
    if value not in DEPTHS:
        raise argparse.ArgumentTypeError(f'Choose a depth from {DEPTHS}')
    return value


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str
    epochs: int = 240
    batch_size: int = 64
    workers: int = 4
    lr: float = .05
    seed: int = 18
    device: str = 'auto'
    threads: int = 4
    profile: bool = True


def add_training_args(parser):
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'Data')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs')
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=18)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--no-profile', action='store_true')


def training_config(args):
    if min(args.epochs, args.threads) < 1 or args.batch_size < 2 or args.workers < 0 or args.lr <= 0:
        raise ValueError('Invalid training settings')
    return TrainConfig(str(args.data_dir.resolve()), args.epochs, args.batch_size,
                       args.workers, args.lr, args.seed, args.device, args.threads, not args.no_profile)


def output_root(args):
    return args.out.resolve()


def method_config(method, epochs, temperature=None, alpha=None, weight=None):
    default = defaults(method)
    temperature = default.temperature if temperature is None else temperature
    alpha = default.alpha if alpha is None else alpha
    if temperature <= 0 or not 0 <= alpha <= 1 or (weight is not None and weight < 0):
        raise ValueError('Require T > 0, 0 <= alpha <= 1, weight >= 0')
    return DistillConfig(temperature, alpha, weight, epochs)


def teacher_dir(root, depth, seed):
    return root / 'teachers' / f'resnet{depth}' / f'seed{seed}'


def student_dir(root, student, teacher, method, config, seed):
    base = root / 'students' / f'resnet{student}'
    if method == 'vanilla':
        return base / 'vanilla' / f'seed{seed}'
    suffix = f'T{config.temperature:g}_a{config.alpha:g}'
    if config.weight is not None:
        suffix += f'_w{config.weight:g}'
    return base / f'from_resnet{teacher}' / method / suffix / f'seed{seed}'


def select_methods(values):
    if 'all' in values:
        if len(values) != 1:
            raise ValueError('Use --methods all alone')
        return list(METHODS)
    return list(dict.fromkeys(values))
