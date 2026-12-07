import argparse
from kdbench.config import (add_training_args, training_config, output_root, teacher_dir,
                            student_dir, method_config, select_methods)
from kdbench.distillation import METHODS
from kdbench.trainer import training


def make_plan(experiment, methods, epochs):
    jobs = set()
    if experiment in ('capacity', 'all'):
        for t, s in [(44, 32), (56, 32), (110, 32), (110, 14), (110, 20), (110, 56)]:
            jobs.add((None, s, 'vanilla', 4., .5))
            for method in methods:
                dc = method_config(method, epochs)
                jobs.add((t, s, method, dc.temperature, dc.alpha))
    if experiment in ('sensitivity', 'all'):
        jobs.add((None, 32, 'vanilla', 4., .5))
        jobs.update((110, 32, 'kd', float(t), .5) for t in (1, 2, 4, 6, 8, 16))
        jobs.update((110, 32, 'kd', 4., a) for a in (.1, .3, .5, .7, .9, 1.))
    return sorted(jobs, key=lambda j: (j[0] is not None, j[0] or 0, j[1], j[2], j[3], j[4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    parser.add_argument('--experiment', required=True, choices=('capacity', 'sensitivity', 'all'))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['kd', 'at', 'rkd', 'dkd'],
                        help='Representative capacity methods only; sensitivity always uses KD')
    args = parser.parse_args()
    config = training_config(args)
    root = output_root(args)
    jobs = make_plan(args.experiment, select_methods(args.methods), args.epochs)
    required = {teacher_dir(root, t, args.seed)/'best.pth' for t, _, _, _, _ in jobs if t is not None}
    missing = sorted(path for path in required if not path.is_file())
    if missing and not args.dry_run:
        parser.error('Train the following teachers separately first:\n'+'\n'.join(map(str,missing)))
    print(f'{len(jobs)} student configurations (completed configurations reused).')
    for t, s, m, T, a in jobs:
        dc = method_config(m, args.epochs, T, a)
        out = student_dir(root, s, t, m, dc, args.seed)
        path = teacher_dir(root, t, args.seed)/'best.pth' if t else None
        print(f'{t or "none"} -> {s}: {m} T={T:g} alpha={a:g}', flush=True)
        if not args.dry_run:
            training(depth=s, method=m, config=config, distill_config=dc, out=out,
                     teacher_depth=t, teacher_path=path, resume=args.resume)


if __name__ == '__main__':
    main()
