import argparse
from pathlib import Path

from kdbench.config import (add_training_args, depth, training_config, output_root,
                            teacher_dir, student_dir, method_config, select_methods)
from kdbench.distillation import METHODS
from kdbench.trainer import training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    parser.add_argument('--teacher', type=depth, default=110)
    parser.add_argument('--student', type=depth, default=32)
    parser.add_argument('--teacher-ckpt', type=Path)
    parser.add_argument('--methods', nargs='+', required=True, choices=('all', 'vanilla', *METHODS))
    parser.add_argument('--temperature', type=float)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--weight', type=float)
    args = parser.parse_args()
    methods = select_methods(args.methods)
    config = training_config(args)
    root = output_root(args)
    teacher = args.teacher_ckpt or teacher_dir(root, args.teacher, args.seed)/'best.pth'
    if (args.alpha is not None or args.temperature is not None or args.weight is not None) and len(methods) != 1:
        parser.error('Override distillation parameters one method at a time')
    needs_teacher = any(m != 'vanilla' and not (m == 'kd' and args.alpha == 0) for m in methods)
    if not args.dry_run and needs_teacher and not teacher.is_file():
        parser.error(f'Teacher checkpoint missing: {teacher}')

    for method in methods:
        dc = method_config(method, args.epochs, args.temperature, args.alpha, args.weight)
        actual = 'vanilla' if method == 'kd' and dc.alpha == 0 else method
        if actual == 'vanilla':
            dc = method_config('vanilla', args.epochs)
        out = student_dir(root, args.student, args.teacher, actual, dc, args.seed)
        print(f'{method}: ResNet-{args.student} -> {out}', flush=True)
        if not args.dry_run:
            training(depth=args.student, method=actual, config=config, distill_config=dc, out=out,
                teacher_depth=args.teacher if actual != 'vanilla' else None,
                teacher_path=teacher if actual != 'vanilla' else None, resume=args.resume)


if __name__ == '__main__':
    main()
