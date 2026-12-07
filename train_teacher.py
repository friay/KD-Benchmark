import argparse
from kdbench.config import add_training_args, depth, training_config, output_root, teacher_dir, method_config
from kdbench.trainer import training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    parser.add_argument('--model', type=depth, default=110)
    args = parser.parse_args()
    config = training_config(args)
    out = teacher_dir(output_root(args), args.model, config.seed)
    if args.dry_run:
        print(f'Train ResNet-{args.model} independently -> {out}')
        return
    training(depth=args.model, method='vanilla', config=config, distill_config=method_config('vanilla', config.epochs),
             out=out, role='teacher', resume=args.resume)


if __name__ == '__main__':
    main()
