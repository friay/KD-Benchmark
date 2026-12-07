import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from kdbench.config import ROOT
from kdbench.distillation import METHODS, GROUPS, defaults

COLORS = {'baseline': '#777777', 'response': '#4077ad',
          'feature': '#39926e', 'relation': '#8967ac'}
PLOTS = ('accuracy', 'cost', 'deployment', 'convergence', 'confusion',
         'teacher_capacity', 'student_capacity', 'temperature', 'weight')
MAIN_PLOTS = {'accuracy', 'cost', 'deployment', 'convergence', 'confusion'}
METRICS = ('top1', 'top5', 'gain_pp', 'best_val_top1', 'train_seconds',
           'peak_cuda_mib', 'params', 'macs', 'flops_conv_linear',
           'model_file_mib', 'latency_ms_b1', 'throughput_b32_ips', 'ece')


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def aggregate(frame, keys, metrics, path):
    if frame.empty:
        return pd.DataFrame()
    out = frame.groupby(keys, dropna=False)[metrics].agg(['mean', 'std', 'count'])
    out.columns = ['_'.join(col) for col in out.columns]
    out = out.reset_index()
    out.to_csv(path, index=False)
    return out


def lines(frame, x, y, path):
    if frame.empty or y + '_mean' not in frame:
        print(f'Skip {path.name}: no matching results.')
        return
    frame = frame.dropna(subset=[x, y + '_mean'])
    if frame.empty:
        print(f'Skip {path.name}: no valid {y} values.')
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, g in frame.groupby('method'):
        g = g.sort_values(x)
        ax.errorbar(g[x], g[y + '_mean'], yerr=g[y + '_std'].fillna(0),
                    marker='o', capsize=3, label=method)
    ax.set(xlabel=x, ylabel=y + (' (pp)' if y == 'gain_pp' else ' (%)'))
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, path)


def load_results(runs):
    rows, configs = [], []
    for path in sorted(runs.rglob('summary.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        config_path = path.parent / 'config.json'
        if not config_path.is_file():
            print(f'WARNING: missing {config_path}; skip {path}.')
            continue
        cfg = json.loads(config_path.read_text(encoding='utf-8'))
        rows.append(dict(row, run=str(path.parent)))
        configs.append(cfg)
    if not rows:
        raise SystemExit('No experiment results found.')

    df = pd.DataFrame(rows)
    if len(df[['hardware', 'torch', 'device']].drop_duplicates()) > 1:
        print('WARNING: mixed hardware/software; timing comparisons may be invalid.')
    protocols = {tuple(cfg['training'][k] for k in
                       ('data_dir', 'epochs', 'batch_size', 'lr', 'workers'))
                 for cfg in configs}
    if len(protocols) > 1:
        print('WARNING: mixed training protocols; use separate output roots before comparing.')

    vanilla = df[(df.role == 'student') & (df.method == 'vanilla')].set_index(['student', 'seed']).top1
    # A duplicated baseline cannot be paired unambiguously with a distilled run.
    duplicated = vanilla.index.duplicated(keep=False)
    if duplicated.any():
        print('WARNING: duplicate Vanilla baselines; gain_pp is unavailable for those depth/seed pairs.')
        vanilla = vanilla[~duplicated]
    df['gain_pp'] = [r.top1 - vanilla.get((r.student, r.seed), np.nan)
                     if r.role == 'student' else np.nan for r in df.itertuples()]
    metrics = [k for k in METRICS if k in df and pd.api.types.is_numeric_dtype(df[k])]

    default_mask = []
    for row, cfg in zip(rows, configs):
        c = cfg['distillation']
        default = defaults(row['method'])
        default_mask.append(c['weight'] is None and c['temperature'] == default.temperature
                            and c['alpha'] == default.alpha)
    regular = df[np.array(default_mask, dtype=bool)].copy()
    return df, regular, metrics


def select_main_results(regular):
    main_df = regular[((regular.role == 'teacher') & (regular.student == 110))
                      | ((regular.role == 'student') & (regular.student == 32)
                         & ((regular.method == 'vanilla') | (regular.teacher == 110)))].copy()
    main_df['label'] = np.where(main_df.role == 'teacher', 'Teacher',
                               np.where(main_df.method == 'vanilla', 'Vanilla', main_df.method))
    expected = {'Teacher', 'Vanilla', *METHODS}
    print('Missing main results:', ', '.join(sorted(expected - set(main_df.label))) or 'none')
    return main_df


def plot_accuracy(main_summary, out):
    if main_summary.empty:
        print('Skip accuracy: no main results.')
        return
    order = {m: i for i, m in enumerate(['Teacher', 'Vanilla', *METHODS])}
    for cat in ('all', *GROUPS):
        subset = main_summary if cat == 'all' else main_summary[main_summary.category == cat]
        if subset.empty:
            continue
        subset = subset.assign(order=subset.label.map(order)).sort_values('order')
        fig, ax = plt.subplots(figsize=(10 if cat == 'all' else 7, 4))
        ax.bar(subset.label, subset.top1_mean, yerr=subset.top1_std.fillna(0),
               color=[COLORS[c] for c in subset.category], capsize=3)
        ax.set_ylabel('Test Top-1 (%)')
        ax.tick_params(axis='x', rotation=40)
        save(fig, out / f'{cat}_accuracy.png')


def plot_training_cost(main_summary, out):
    if main_summary.empty or 'train_seconds_mean' not in main_summary:
        print('Skip cost: no training time results.')
        return
    distilled = main_summary[main_summary.category != 'baseline'].dropna(
        subset=['train_seconds_mean', 'top1_mean'])
    if distilled.empty:
        print('Skip cost: no completed distillation runs.')
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for r in distilled.itertuples():
        ax.scatter(r.train_seconds_mean / 3600, r.top1_mean, color=COLORS[r.category])
        ax.annotate(r.label, (r.train_seconds_mean / 3600, r.top1_mean), fontsize=8)
    ax.set(xlabel='Training hours', ylabel='Test Top-1 (%)')
    save(fig, out / 'accuracy_cost.png')


def report_deployment(main_summary, out):
    if main_summary.empty:
        print('Skip deployment: no main results.')
        return
    efficiency = main_summary[main_summary.label.isin(['Teacher', 'Vanilla'])]
    if efficiency.empty:
        print('Skip deployment: no Teacher or Vanilla results.')
        return
    efficiency.to_csv(out / 'deployment.csv', index=False)
    if not {'Teacher', 'Vanilla'}.issubset(efficiency.label):
        print('Skip compression.json: both Teacher and Vanilla are required.')
        return
    t = efficiency[efficiency.label == 'Teacher'].iloc[0]
    s = efficiency[efficiency.label == 'Vanilla'].iloc[0]
    ratios = {}
    for k in ('params', 'macs', 'model_file_mib', 'latency_ms_b1'):
        key = k + '_mean'
        if key in t and np.isfinite(t[key]) and np.isfinite(s[key]) and s[key] > 0:
            ratios[k + '_ratio'] = float(t[key] / s[key])
    if ratios:
        (out / 'compression.json').write_text(json.dumps(ratios, indent=2), encoding='utf-8')
    else:
        print('Skip compression.json: no valid compression metrics.')


def plot_convergence(main_df, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, g in main_df.groupby('label'):
        if label not in ('Teacher', 'Vanilla', 'kd', 'at', 'dkd', 'rkd'):
            continue
        path = Path(g.sort_values('seed').iloc[0].run) / 'history.csv'
        if not path.is_file():
            print(f'WARNING: missing {path}; skip {label}.')
            continue
        h = pd.read_csv(path)
        if h.empty or not {'epoch', 'val_top1'}.issubset(h.columns):
            print(f'WARNING: incomplete history: {path}; skip {label}.')
            continue
        ax.plot(h.epoch, h.val_top1, label=label)
    if not ax.lines:
        plt.close(fig)
        print('Skip convergence: no available training histories.')
        return
    ax.set(xlabel='Epoch', ylabel='Validation Top-1 (%)')
    ax.legend()
    save(fig, out / 'convergence.png')


def plot_confusion(main_df, out):
    plotted = False
    for label, g in main_df.groupby('label'):
        if label not in ('Teacher', 'Vanilla', 'kd'):
            continue
        path = Path(g.sort_values('seed').iloc[0].run) / 'confusion.npy'
        if not path.is_file():
            print(f'WARNING: missing {path}; skip {label}.')
            continue
        cm = np.load(path)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        fig.colorbar(im, ax=ax)
        ax.set(xlabel='Prediction', ylabel='True class')
        save(fig, out / f'confusion_{label}.png')
        plotted = True
    if not plotted:
        print('Skip confusion: no available confusion matrices.')


def plot_capacity(frame, x, name, metrics, out):
    # Only methods with at least two different depth settings are plotted.
    if not frame.empty:
        frame = frame.groupby('method').filter(lambda g: g[x].nunique() > 1)
    a = aggregate(frame, ['method', x], metrics, out / f'{name}.csv')
    lines(a, x, 'top1', out / f'{name}_accuracy.png')
    lines(a, x, 'gain_pp', out / f'{name}_gain.png')


def plot_teacher_capacity(regular, metrics, out):
    frame = regular[(regular.role == 'student') & (regular.method != 'vanilla')
                    & (regular.student == 32) & regular.teacher.isin([44, 56, 110])]
    plot_capacity(frame, 'teacher', 'teacher_capacity', metrics, out)


def plot_student_capacity(regular, metrics, out):
    frame = regular[(regular.role == 'student')
                    & ((regular.teacher == 110) | (regular.method == 'vanilla'))
                    & regular.student.isin([14, 20, 32, 56])]
    plot_capacity(frame, 'student', 'student_capacity', metrics, out)


def select_kd(df):
    return df[(df.role == 'student') & (df.student == 32)
              & (df.teacher == 110) & (df.method == 'kd')]


def plot_temperature(df, metrics, out):
    kd = select_kd(df)
    frame = kd[(kd.alpha == .5) & kd.temperature.isin([1, 2, 4, 6, 8, 16])]
    a = aggregate(frame, ['method', 'temperature'], metrics, out / 'temperature.csv')
    lines(a, 'temperature', 'best_val_top1', out / 'temperature_validation.png')


def plot_weight(df, regular, metrics, out):
    kd = select_kd(df)
    baseline = regular[(regular.role == 'student') & (regular.student == 32)
                       & (regular.method == 'vanilla')].assign(method='kd', alpha=0., temperature=4.)
    frame = pd.concat([kd[(kd.temperature == 4) & kd.alpha.isin([.1, .3, .5, .7, .9, 1.])], baseline])
    a = aggregate(frame, ['method', 'alpha'], metrics, out / 'weight.csv')
    lines(a, 'alpha', 'best_val_top1', out / 'weight_validation.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    parser.add_argument('--plot', nargs='+', choices=('all', *PLOTS), default=['all'],
                        help='Select one or more tasks; default: all')
    args = parser.parse_args()
    if 'all' in args.plot and len(args.plot) != 1:
        parser.error('Use --plot all alone')
    selected = PLOTS if 'all' in args.plot else tuple(dict.fromkeys(args.plot))
    args.out.mkdir(parents=True, exist_ok=True)

    df, regular, metrics = load_results(args.runs)
    df.to_csv(args.out / 'all_runs.csv', index=False)

    main_df = main_summary = None
    if MAIN_PLOTS.intersection(selected):
        main_df = select_main_results(regular)
        main_summary = aggregate(main_df, ['label', 'category'], metrics,
                                 args.out / 'main_summary.csv')

    tasks = {
        'accuracy': (plot_accuracy, (main_summary, args.out)),
        'cost': (plot_training_cost, (main_summary, args.out)),
        'deployment': (report_deployment, (main_summary, args.out)),
        'convergence': (plot_convergence, (main_df, args.out)),
        'confusion': (plot_confusion, (main_df, args.out)),
        'teacher_capacity': (plot_teacher_capacity, (regular, metrics, args.out)),
        'student_capacity': (plot_student_capacity, (regular, metrics, args.out)),
        'temperature': (plot_temperature, (df, metrics, args.out)),
        'weight': (plot_weight, (df, regular, metrics, args.out)),
    }
    for name in selected:
        print(f'[{name}]', flush=True)
        func, params = tasks[name]
        func(*params)
    print(f'{len(df)} runs aggregated in {args.out}')


if __name__ == '__main__':
    main()
