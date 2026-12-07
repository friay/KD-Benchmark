"""Publication figures from existing KD-Benchmark results; no PyTorch or training.

Usage: python visualize_paper.py
       python visualize_paper.py --lang zh --formats pdf png svg
       python visualize_paper.py --runs /path/to/runs --seed 18
See PAPER_FIGURES.md for units, statistical conventions, and figure captions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "response": ["kd", "dkd", "ctkd", "lskd", "rld", "gdkd"],
    "feature": ["fitnet", "at", "nst", "reviewkd"],
    "relation": ["sp", "rkd", "dist"],
}
NAMES = {m: m.upper() for group in GROUPS.values() for m in group}
NAMES.update(Teacher="Teacher", Vanilla="Vanilla", vanilla="Vanilla",
             fitnet="FitNet", reviewkd="ReviewKD")
COLORS = dict(baseline="#666666", response="#0072B2", feature="#D55E00", relation="#009E73")
MARKERS = dict(baseline="D", response="o", feature="s", relation="^")
METHOD_STYLES = {
    "vanilla": ("#666666", "D", "--"), "kd": ("#0072B2", "o", "-"),
    "dkd": ("#D55E00", "s", "--"), "at": ("#009E73", "^", "-."),
    "rkd": ("#CC79A7", "v", ":"), "Teacher": ("#222222", "D", "-"),
    "gdkd": ("#AA4499", "P", "-"),
}
FIGURES = ("main", "deployment", "cost", "teacher_capacity", "student_capacity",
           "sensitivity", "calibration", "convergence", "confusion")


def number(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else math.nan


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def configure(lang, font):
    installed = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ([font] if font else
                  ["Noto Serif CJK SC", "Source Han Serif SC", "SimSun", "Microsoft YaHei"]
                  if lang == "zh" else ["Times New Roman", "STIXGeneral", "DejaVu Serif"])
    selected = next((name for name in candidates if name in installed), None)
    if not selected:
        raise ValueError("Requested font unavailable. Install a matching font or use --lang en / --font NAME.")
    plt.rcParams.update({
        "font.family": selected, "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 10, "axes.titleweight": "normal", "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8.5,
        "axes.linewidth": .65, "lines.linewidth": 1.35, "lines.markersize": 4.5,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "axes.unicode_minus": False, "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return selected


class PaperPlots:
    def __init__(self, args):
        self.args = args
        self.source = args.results.resolve()
        self.out = args.out.resolve()
        self.sources, self.records, self.skipped = {}, [], []
        self.main = self.table("main_summary.csv")
        self.by_label = {r["label"]: r for r in self.main}
        if len(self.by_label) != len(self.main):
            raise ValueError("Duplicate labels in main_summary.csv; aggregate runs first.")
        expected = {"Teacher", "Vanilla", *NAMES.keys()} - {"vanilla"}
        missing = expected - self.by_label.keys()
        if missing:
            raise ValueError(f"Missing main results: {sorted(missing)}")
        self.order = ["Teacher", "Vanilla"]
        for methods in GROUPS.values():
            self.order.extend(sorted(methods, key=lambda m: -number(self.by_label[m], "top1_mean")))
        for row in self.main:
            self.validate_stats(row, "top1")

    def tr(self, en, zh):
        return zh if self.args.lang == "zh" else en

    def track(self, path):
        self.sources[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()

    def table(self, name):
        path = self.source / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")
        self.track(path)
        return read_csv(path)

    @staticmethod
    def validate_stats(row, metric):
        mean, count = number(row, metric + "_mean"), number(row, metric + "_count")
        if not math.isfinite(mean) or not math.isfinite(count) or count < 1:
            raise ValueError(f"Invalid {metric} mean/count: {row}")
        std = number(row, metric + "_std")
        if count > 1 and (not math.isfinite(std) or std < 0):
            raise ValueError(f"Repeated runs require a valid SD for {metric}: {row}")

    def style(self, ax, axis="y"):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#dddddd", linewidth=.5, alpha=.8)
        ax.tick_params(direction="out", length=3)

    def title(self, ax, letter, en, zh):
        ax.set_title(f"({letter}) {self.tr(en, zh)}", loc="left", pad=9)

    def save(self, fig, stem, caption):
        files = []
        # Fixed physical dimensions are retained; avoid tight cropping changing panel sizes.
        for fmt in self.args.formats:
            target = self.out / f"{stem}.{fmt}"
            fig.savefig(target, dpi=self.args.dpi)
            files.append(target.name)
        self.records.append(dict(figure=stem, files=files, caption_zh=caption,
                                 width_inches=float(fig.get_figwidth()),
                                 height_inches=float(fig.get_figheight())))
        plt.close(fig)
        print(f"[saved] {stem}")

    def points(self, ax, rows, metric, y, scale=1):
        for row, pos in zip(rows, y):
            self.validate_stats(row, metric)
            category = row.get("category", "baseline")
            value = number(row, metric + "_mean") * scale
            ax.plot(value, pos, marker=MARKERS[category], color=COLORS[category],
                    linestyle="none", markersize=5)
            if number(row, metric + "_count") > 1:
                ax.errorbar(value, pos, xerr=number(row, metric + "_std") * scale,
                            fmt="none", ecolor=COLORS[category], capsize=2, linewidth=.8)
            text = f"{value:+.2f}" if metric == "gain_pp" else f"{value:.2f}"
            ax.annotate(text, (value, pos), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.25))

    def category_legend(self, fig, baseline=True):
        labels = [self.tr("Baseline", "基线"), self.tr("Response", "响应蒸馏"),
                  self.tr("Feature", "特征蒸馏"), self.tr("Relation", "关系蒸馏")]
        handles = [Line2D([], [], color=COLORS[c], marker=MARKERS[c], linestyle="none", label=l)
                   for c, l in zip(COLORS, labels) if baseline or c != "baseline"]
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(.53, .995))

    def main_plot(self):
        rows = [self.by_label[m] for m in self.order]
        y = np.arange(len(rows))
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.2), sharey=True)
        fig.subplots_adjust(left=.15, right=.97, bottom=.12, top=.87, wspace=.25)
        for ax in axes:
            self.style(ax, "x")
            ax.set_ylim(len(rows)-.4, -.7)
            for boundary in (1.5, 7.5, 11.5):
                ax.axhline(boundary, color="#cccccc", linewidth=.6)
        axes[0].set_yticks(y, [NAMES[m] for m in self.order])
        self.points(axes[0], rows, "top1", y)
        baseline = number(self.by_label["Vanilla"], "top1_mean")
        teacher = number(self.by_label["Teacher"], "top1_mean")
        axes[0].axvline(baseline, color="#999999", ls=":", lw=.9)
        axes[0].axvline(teacher, color="#555555", ls="--", lw=.9)
        axes[0].set_xlim(min(number(r, "top1_mean") for r in rows)-.45,
                         max(number(r, "top1_mean") for r in rows)+.85)
        axes[0].set_xlabel(self.tr("Test Top-1 accuracy (%)", "测试集 Top-1 准确率（%）"))
        self.title(axes[0], "a", "Classification accuracy", "分类准确率")
        self.points(axes[1], rows[1:], "gain_pp", y[1:])
        axes[1].text(.03, 0, self.tr("Reference teacher", "参考教师"),
                     transform=axes[1].get_yaxis_transform(), va="center", color="#666666", fontsize=8)
        axes[1].axvline(0, color="#999999", ls=":", lw=.9)
        gains = [number(r, "gain_pp_mean") for r in rows[1:]]
        axes[1].set_xlim(min(0, min(gains))-.2, max(gains)+.8)
        axes[1].set_xlabel(self.tr("Gain over Vanilla (pp)", "相对普通学生的增益（百分点）"))
        self.title(axes[1], "b", "Distillation gain", "蒸馏增益")
        self.category_legend(fig)
        self.save(fig, "fig01_main_comparison", "ResNet-110→ResNet-32 主实验。方法按蒸馏类别分组，并在组内按测试准确率降序排列；虚线和点线分别标记教师与普通学生准确率。增益单位为百分点。单次实验不绘制误差棒；重复实验显示均值±样本标准差。")

    def deployment(self):
        method = self.args.deployment_method
        rows = [self.by_label[k] for k in ("Teacher", "Vanilla", method)]
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.5))
        fig.subplots_adjust(left=.10, right=.97, top=.92, bottom=.12, hspace=.65, wspace=.33)
        specs = [("params", 1e-6, "Parameters (M)", "参数量（百万）"),
                 ("macs", 1e-6, "MACs (M)", "乘加运算量（百万）"),
                 ("model_file_mib", 1, "Checkpoint size (MiB)", "权重文件大小（MiB）"),
                 ("latency_ms_b1", 1, "Latency, batch = 1 (ms)", "单图推理延迟（ms）")]
        for letter, ax, (key, scale, en, zh) in zip("abcd", axes.flat, specs):
            vals = [number(r, key+"_mean")*scale for r in rows]
            if not all(math.isfinite(v) and v > 0 for v in vals):
                raise ValueError(f"Invalid deployment metric: {key}")
            ax.bar(range(3), vals, width=.52, color=["#444444", "#aaaaaa", "#0072B2"],
                   edgecolor="white", linewidth=.6)
            for i, (value, row) in enumerate(zip(vals, rows)):
                ax.text(i, value+max(vals)*.045, f"{value:.2f}", ha="center", fontsize=8)
                if number(row, key+"_count") > 1:
                    self.validate_stats(row, key)
                    ax.errorbar(i, value, yerr=number(row, key+"_std")*scale,
                                fmt="none", color="#222222", capsize=2)
            ax.set_xticks(range(3), ["R110\nTeacher", "R32\nVanilla", f"R32\n{NAMES[method]}"])
            ax.set_ylim(0, max(vals)*1.28)
            self.title(ax, letter, en, zh)
            self.style(ax)
        self.save(fig, "fig02_deployment", f"教师、普通学生与 {NAMES[method]} 学生的部署成本。MACs 仅统计卷积和全连接，输入为 1×3×32×32；文件大小使用 MiB。推理延迟为设备上预热后的中位数，不含数据加载与预处理。两种学生结构相同，延迟小幅差异不代表蒸馏方法带来结构加速。")

    def cost(self):
        rows = [r for r in self.main if r["category"] != "baseline"]
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        fig.subplots_adjust(left=.105, right=.96, bottom=.16, top=.86)
        self.style(ax)
        offsets = {"gdkd": (6, -1), "dist": (6, 5), "lskd": (-6, 9),
                   "dkd": (6, -1), "reviewkd": (-6, 5), "rld": (6, -1),
                   "ctkd": (-6, -12), "sp": (6, 0), "kd": (6, 5),
                   "at": (6, 5), "rkd": (6, 5), "nst": (6, 5), "fitnet": (6, 5)}
        for row in rows:
            x, y = number(row, "train_seconds_mean")/3600, number(row, "top1_mean")
            cat, method = row["category"], row["label"]
            ax.plot(x, y, marker=MARKERS[cat], color=COLORS[cat], linestyle="none", ms=5)
            dx, dy = offsets.get(method, (6, 5))
            ax.annotate(NAMES[method], (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left", fontsize=8)
        ax.margins(x=.12, y=.15)
        ax.set_xlabel(self.tr("Student training time (h)", "学生训练时间（小时）"))
        ax.set_ylabel(self.tr("Test Top-1 accuracy (%)", "测试集 Top-1 准确率（%）"))
        self.category_legend(fig, baseline=False)
        self.save(fig, "fig03_training_tradeoff", "主实验各蒸馏方法的准确率与学生训练时间。训练时间不含教师预训练、验证、保存与测试；FitNet 包含额外 20 个 hint epoch，其余方法为 240 epoch。横轴不是推理成本。")

    def curve(self, ax, rows, xkey, metric, label, style):
        rows = sorted(rows, key=lambda r: number(r, xkey))
        for row in rows:
            self.validate_stats(row, metric)
        x = [number(r, xkey) for r in rows]
        y = [number(r, metric+"_mean") for r in rows]
        color, marker, line = style
        ax.plot(x, y, color=color, marker=marker, linestyle=line, label=label)
        for xx, yy, row in zip(x, y, rows):
            if number(row, metric+"_count") > 1:
                ax.errorbar(xx, yy, yerr=number(row, metric+"_std"), fmt="none",
                            ecolor=color, capsize=2, lw=.8)
        return x, y

    def capacity(self, kind):
        rows = self.table(f"{kind}_capacity.csv")
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25))
        fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.78, wspace=.30)
        for method in ("vanilla", "kd", "dkd", "at", "rkd"):
            subset = [r for r in rows if r["method"] == method]
            if not subset:
                continue
            for ax, metric in zip(axes, ["top1", "gain_pp"]):
                self.curve(ax, subset, kind, metric, NAMES[method], METHOD_STYLES[method])
        for ax in axes:
            self.style(ax)
            ax.set_xticks(sorted({number(r, kind) for r in rows}))
            ax.set_xlabel(self.tr(f"{kind.capitalize()} ResNet depth", "教师 ResNet 深度" if kind == "teacher" else "学生 ResNet 深度"))
            ax.margins(x=.08, y=.16)
        axes[0].set_ylabel(self.tr("Test Top-1 accuracy (%)", "测试集 Top-1 准确率（%）"))
        axes[1].set_ylabel(self.tr("Gain over Vanilla (pp)", "相对普通学生的增益（百分点）"))
        axes[1].axhline(0, color="#aaaaaa", ls=":", lw=.7)
        self.title(axes[0], "a", "Classification accuracy", "分类准确率")
        self.title(axes[1], "b", "Distillation gain", "蒸馏增益")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.54, 1))
        prefix = "fig04" if kind == "teacher" else "fig05"
        caption = ("固定学生 ResNet-32，改变教师深度。" if kind == "teacher" else
                   "固定教师 ResNet-110，改变学生深度；每个增益均相对于同深度普通学生计算。")
        self.save(fig, f"{prefix}_{kind}_capacity", caption+"连线仅连接实测配置，不表示未测配置的性能；单种子不显示误差棒。")

    def sensitivity(self):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
        fig.subplots_adjust(left=.09, right=.98, bottom=.20, top=.79, wspace=.28)
        for ax, name, key, letter in zip(axes, ["temperature.csv", "weight.csv"], ["temperature", "alpha"], "ab"):
            rows = self.table(name)
            self.curve(ax, rows, key, "best_val_top1", self.tr("Validation", "验证集"), ("#0072B2", "o", "-"))
            self.curve(ax, rows, key, "top1", self.tr("Test", "测试集"), ("#888888", "s", "--"))
            # Highlight validation maximum only. Do not select hyperparameters by test accuracy.
            best = max(number(r, "best_val_top1_mean") for r in rows)
            for row in rows:
                if math.isclose(number(row, "best_val_top1_mean"), best):
                    ax.plot(number(row, key), best, marker="o", ms=9, mfc="none", mec="#0072B2", mew=1)
            ax.set_xticks(sorted({number(r, key) for r in rows}))
            ax.set_xlabel(self.tr("Temperature T" if key == "temperature" else "KD weight alpha", "蒸馏温度 T" if key == "temperature" else "蒸馏权重 α"))
            ax.set_ylabel(self.tr("Top-1 accuracy (%)", "Top-1 准确率（%）"))
            self.title(ax, letter, "Temperature (alpha = 0.5)" if key == "temperature" else "Loss weight (T = 4)",
                       "温度敏感性（α = 0.5）" if key == "temperature" else "权重敏感性（T = 4）")
            ax.margins(x=.07, y=.18)
            self.style(ax)
        handles, labels = axes[0].get_legend_handles_labels()
        handles.append(Line2D([], [], marker="o", ms=8, mfc="none", mec="#0072B2", linestyle="none"))
        labels.append(self.tr("Best validation", "验证集最高值"))
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.53, 1))
        self.save(fig, "fig06_kd_sensitivity", "经典 KD 的单因素敏感性实验，师生为 ResNet-110→ResNet-32。实线为最佳验证准确率，虚线为对应验证选模 checkpoint 的测试准确率；空心外圈仅标记验证集最高值。α=0 复用普通学生。不使用测试集选参，两条扫描不能推断未经测试的联合参数组合。")

    def calibration(self):
        rows = sorted(self.main, key=lambda r: number(r, "ece_mean"))
        fig, ax = plt.subplots(figsize=(3.5, 4.6))
        fig.subplots_adjust(left=.28, right=.96, bottom=.13, top=.92)
        y = np.arange(len(rows))
        self.points(ax, rows, "ece", y, scale=100)
        ax.set_yticks(y, [NAMES[r["label"]] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, max(number(r, "ece_mean")*100 for r in rows)+3)
        ax.set_xlabel(self.tr("ECE (%) — lower is better", "ECE（%），越低越好"))
        self.style(ax, "x")
        self.save(fig, "fig07_calibration", "主实验模型的期望校准误差 ECE，按误差升序排列。使用 15 个等宽置信度区间，将 CSV 中 0–1 范围的 ECE 乘 100 后以百分数显示。ECE 衡量置信度校准，不能替代准确率；本图不是可靠性曲线。")

    def raw_runs(self):
        if not self.args.runs:
            return {}
        root = self.args.runs.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Runs directory does not exist: {root}")
        found = {}
        for path in sorted(root.rglob("summary.json")):
            self.track(path)
            row = json.loads(path.read_text(encoding="utf-8"))
            if int(row.get("seed", -1)) != self.args.seed:
                continue
            label = "Teacher" if row.get("role") == "teacher" else "Vanilla" if row.get("method") == "vanilla" else row.get("method")
            if label not in self.by_label or int(row.get("student", -1)) != (110 if label == "Teacher" else 32):
                continue
            if label not in ("Teacher", "Vanilla"):
                if row.get("teacher") != 110 or row.get("temperature") != (2 if label == "lskd" else 4) or row.get("alpha") != .5:
                    continue
                cfg_path = path.parent / "config.json"
                if not cfg_path.exists():
                    continue
                self.track(cfg_path)
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if cfg["distillation"].get("weight") is not None:
                    continue
            if label in found:
                raise ValueError(f"Ambiguous raw run for {label}, seed {self.args.seed}")
            if number(self.by_label[label], "top1_count") == 1 and not math.isclose(float(row["top1"]), number(self.by_label[label], "top1_mean"), abs_tol=.005):
                raise ValueError(f"Raw summary does not match CSV: {path}")
            found[label] = (path.parent, row)
        return found

    def convergence(self, raw):
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        fig.subplots_adjust(left=.09, right=.97, bottom=.17, top=.82)
        plotted = []
        for label in ("Teacher", "Vanilla", "kd", "dkd", "at", "rkd", "gdkd"):
            if label not in raw or not (raw[label][0]/"history.csv").is_file():
                continue
            path = raw[label][0]/"history.csv"
            self.track(path)
            rows = read_csv(path)
            x, y = [number(r, "epoch") for r in rows], [number(r, "val_top1") for r in rows]
            if not rows or not all(math.isfinite(v) for v in x+y):
                raise ValueError(f"Invalid history: {path}")
            color, marker, line = METHOD_STYLES.get(label, METHOD_STYLES["vanilla"])
            ax.plot(x, y, label=NAMES[label], color=color, linestyle=line, linewidth=1,
                    marker=marker, markevery=max(1, len(x)//12), markersize=3)
            plotted.append(label)
        if not plotted:
            plt.close(fig)
            self.skip("convergence", "No matching history.csv; supply --runs with original run directories.")
            return
        self.style(ax)
        ax.set_xlabel(self.tr("Epoch", "训练轮次"))
        ax.set_ylabel(self.tr("Validation Top-1 accuracy (%)", "验证集 Top-1 准确率（%）"))
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
        self.save(fig, "fig08_convergence", f"主实验原始验证准确率曲线，seed={self.args.seed}；未平滑、未从 PNG 反推数据。实际包含方法：{', '.join(plotted)}。")

    def confusion(self, raw):
        selected = []
        for label in ("Teacher", "Vanilla", "kd", self.args.deployment_method):
            if label in raw and label not in [item[0] for item in selected]:
                path = raw[label][0]/"confusion.npy"
                if path.is_file():
                    self.track(path)
                    cm = np.load(path, allow_pickle=False)
                    if cm.shape != (100, 100) or not np.isfinite(cm).all() or (cm < 0).any() or (cm.sum(axis=1) <= 0).any():
                        raise ValueError(f"Invalid confusion matrix: {path}")
                    if not math.isclose(100*np.trace(cm)/cm.sum(), float(raw[label][1]["top1"]), abs_tol=.005):
                        raise ValueError(f"Confusion matrix accuracy differs from summary: {path}")
                    selected.append((label, cm/cm.sum(axis=1, keepdims=True)))
        if not selected:
            self.skip("confusion", "No matching confusion.npy; original PNGs cannot provide precise counts.")
            return
        n = len(selected)
        grid = (2, 2) if n == 4 else (1, n)
        fig, axes = plt.subplots(*grid, figsize=(3.5 if n == 1 else 7.2, 6.4 if n == 4 else 3.1), squeeze=False)
        fig.subplots_adjust(left=.07, right=.90, bottom=.12 if n == 4 else .22,
                            top=.94 if n == 4 else .86, wspace=.25, hspace=.35)
        for letter, ax, (label, matrix) in zip("abcd", axes.flat, selected):
            im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, interpolation="nearest", rasterized=True)
            ax.set_xticks([0, 49, 99], [0, 49, 99])
            ax.set_yticks([0, 49, 99], [0, 49, 99])
            ax.set_xlabel(self.tr("Predicted class", "预测类别"))
            if ax is axes.flat[0]:
                ax.set_ylabel(self.tr("True class", "真实类别"))
            self.title(ax, letter, NAMES[label], NAMES[label])
        cax = fig.add_axes([.93, .29, .015, .43])
        fig.colorbar(im, cax=cax, ticks=[0, .5, 1])
        self.save(fig, "fig09_confusion", f"测试集混淆矩阵，seed={self.args.seed}。每行按真实类别样本数归一化；各面板共享 0–1 色标。类别编号使用原始 CIFAR-100 顺序。数据来自原始 confusion.npy。")

    def skip(self, name, reason):
        self.skipped.append(dict(figure=name, reason=reason))
        print(f"[skip] {name}: {reason}")

    def manifest(self, font):
        manifest = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()},
                        font=font, matplotlib=matplotlib.__version__, numpy=np.__version__,
                        source_sha256=self.sources, figures=self.records, skipped=self.skipped,
                        statistics="n=1: point only; n>1: mean +/- sample SD. No significance claim.")
        (self.out/"figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        with (self.out/"figure_captions.txt").open("w", encoding="utf-8") as file:
            for record in self.records:
                file.write(record["figure"]+"\n"+record["caption_zh"]+"\n\n")
            for record in self.skipped:
                file.write("SKIPPED: "+record["figure"]+" — "+record["reason"]+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--out", type=Path, default=ROOT/"results_paper")
    parser.add_argument("--plots", nargs="+", choices=("all", *FIGURES), default=["all"])
    parser.add_argument("--formats", nargs="+", choices=("pdf", "png", "svg"), default=["pdf", "png"])
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    parser.add_argument("--font", help="Installed font family; Chinese output requires CJK coverage")
    parser.add_argument("--runs", type=Path, help="Optional original run tree for history.csv / confusion.npy")
    parser.add_argument("--seed", type=int, default=18, help="Seed for raw histories and confusion matrices only")
    parser.add_argument("--deployment-method", choices=tuple(m for g in GROUPS.values() for m in g), default="gdkd")
    args = parser.parse_args()
    if args.dpi < 150:
        parser.error("Use --dpi >= 150 (600 recommended for manuscript PNGs).")
    if "all" in args.plots and len(args.plots) > 1:
        parser.error("Use --plots all alone.")
    if args.out.resolve() == args.results.resolve() or args.results.resolve() in args.out.resolve().parents:
        parser.error("Output must be outside the original results directory.")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Output directory is nonempty. Choose a NEW --out directory; existing figures are never overwritten.")
    args.formats = list(dict.fromkeys(args.formats))
    font = configure(args.lang, args.font)
    plots = PaperPlots(args)
    plots.out.mkdir(parents=True, exist_ok=True)
    tasks = dict(main=plots.main_plot, deployment=plots.deployment, cost=plots.cost,
                 teacher_capacity=lambda: plots.capacity("teacher"),
                 student_capacity=lambda: plots.capacity("student"),
                 sensitivity=plots.sensitivity, calibration=plots.calibration)
    selected = FIGURES if args.plots == ["all"] else list(dict.fromkeys(args.plots))
    raw = plots.raw_runs() if {"convergence", "confusion"}.intersection(selected) else {}
    for name in selected:
        if name in tasks:
            tasks[name]()
        else:
            getattr(plots, name)(raw)
    plots.manifest(font)
    print(f"Done: {len(plots.records)} figures -> {plots.out}")


if __name__ == "__main__":
    main()
