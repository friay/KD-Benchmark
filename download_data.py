import argparse
from pathlib import Path
from torchvision.datasets import CIFAR100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).parent / 'Data')
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    train = CIFAR100(args.data_dir, train=True, download=True)
    test = CIFAR100(args.data_dir, train=False, download=False)
    print(f'Data ready: {args.data_dir.resolve()} | train={len(train)}, test={len(test)}')


if __name__ == '__main__':
    main()
