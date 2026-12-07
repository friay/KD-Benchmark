<h1 align="center">KD-Benchmark</h1>

<p align="center">
  <strong>Knowledge Distillation on CIFAR-100</strong><br>
  <sub>13 distillation methods &middot; A shared PyTorch training pipeline</sub>
</p>

<p align="center">
  <a href="#supported-methods"><img src="https://img.shields.io/badge/Methods-2563EB?style=flat-square" alt="Supported Methods"></a>&nbsp;
  <a href="#results"><img src="https://img.shields.io/badge/Results-059669?style=flat-square" alt="Results"></a>&nbsp;
  <a href="#getting-started"><img src="https://img.shields.io/badge/Quick_Start-D97706?style=flat-square" alt="Getting Started"></a>&nbsp;
  <a href="#extended-experiments"><img src="https://img.shields.io/badge/Experiments-7C3AED?style=flat-square" alt="Extended Experiments"></a>&nbsp;
  <a href="#repository-structure"><img src="https://img.shields.io/badge/Repository-DB2777?style=flat-square" alt="Repository Structure"></a>
</p>

KD-Benchmark compares **13 knowledge distillation methods** across response-based, feature-based, and relation-based approaches under a shared training pipeline.

## Highlights

- **13 methods, one pipeline.** Shared data splits, training settings, evaluation, and teacher checkpoints, with method-specific distillation objectives.
- **Accuracy and efficiency.** Evaluation includes Top-1/Top-5 accuracy, calibration error, parameter count, MACs, checkpoint size, inference latency, training time, and peak CUDA memory.
- **Capacity analysis.** Controlled experiments vary teacher depth and student depth independently.
- **Parameter sensitivity.** Single-factor sweeps examine temperature and loss weighting in classical KD.

## Supported Methods

| Category | CLI Method | Year | Principle & Implementation Description | Reference |
|:---:|:---:|:---:|:---:|:---:|
| Response | kd | 2015 | Classic temperature KL, T² compensation, true label weight 1-alpha | [Hinton et al.](https://arxiv.org/abs/1503.02531) |
| Response | dkd | 2022 | TCKD, NCKD; 20 epoch warmup; beta=2 for the main network pair | [DKD](https://arxiv.org/abs/2203.08679) |
| Response | ctkd | 2023 | Global-T, gradient reversal, cosine curriculum; temperature range 1–10, unified KD objective, curriculum scheduling adapted | [CTKD, AAAI 2023](https://github.com/zhengli97/CTKD) |
| Response | lskd | 2024 | Per-sample logit z-score; main experiments with T=2, CE=0.1, KD=9 as initial configuration | [Logit Standardization](https://github.com/sunshangquan/logit-standardization-KD) |
| Response | rld | 2025 | SCD: student true-class probability aligned to teacher's max probability; MCD: class-conditional distribution for classes below teacher's true-class logit; skip empty sets; no additional LS | [RLD](https://github.com/zju-SWJ/RLD) |
| Response | gdkd | 2026 | Teacher top-5 vs. remaining classes partition, group probabilities and intra-group KL, weights (1,1,1) referencing res110_res32 configuration | [GDKD](https://github.com/ZaberKo/GDKD) |
| Feature | fitnet | 2015 | Hint stage Stage 2 linear mapping + BN + ReLU, followed by KD; unified 20+240 epochs, non-paper original hyperparameters reproduced item by item | [FitNets](https://arxiv.org/abs/1412.6550) |
| Feature | at | 2017 | Three-stage spatial attention map squared/normalized/MSE | [AT](https://arxiv.org/abs/1612.03928) |
| Feature | nst | 2017 | Three-stage quadratic polynomial kernel MMD | [NST](https://arxiv.org/abs/1707.01219) |
| Feature | reviewkd | 2021 | Deep-to-shallow ABF gated fusion, HCL multi-scale loss; unified four-layer CIFAR adaptation with 64 intermediate channels | [ReviewKD](https://arxiv.org/abs/2104.09044) |
| Relation | sp | 2019 | Three-stage sample Gram matrix normalized matching | [SP](https://arxiv.org/abs/1907.09682) |
| Relation | rkd | 2019 | Normalized distance and angle relations with smooth L1; weights 25/50 | [RKD](https://arxiv.org/abs/1904.05068) |
| Relation | dist | 2022 | Intra-sample inter-class and cross-sample same-class Pearson correlation | [DIST](https://github.com/hunto/DIST_KD) |

## Results

### Main Comparison

CIFAR-100 classification with a ResNet-110 teacher and a ResNet-32 student. Gains are measured against the independently trained student baseline, in percentage points (pp).

![Test accuracy and distillation gains across 13 methods](sec/main_comparison.png)

<table align="center">
  <thead>
    <tr>
      <th align="center">Category</th>
      <th align="center">Model / Method</th>
      <th align="center">Top-1 &uarr;<br>(%)</th>
      <th align="center">Top-5 &uarr;<br>(%)</th>
      <th align="center">Gain &uarr;<br>(pp)</th>
      <th align="center">ECE &darr;<br>(%)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="middle" rowspan="2"><strong>Baseline</strong></td>
      <td align="center">Teacher ResNet-110</td>
      <td align="center">73.47</td>
      <td align="center">92.81</td>
      <td align="center">—</td>
      <td align="center">12.86</td>
    </tr>
    <tr>
      <td align="center">Vanilla ResNet-32</td>
      <td align="center">70.41</td>
      <td align="center">91.77</td>
      <td align="center">+0.00</td>
      <td align="center">9.85</td>
    </tr>
    <tr>
      <td align="center" valign="middle" rowspan="6"><strong>Response</strong></td>
      <td align="center">KD</td>
      <td align="center">72.53</td>
      <td align="center">92.91</td>
      <td align="center">+2.12</td>
      <td align="center">13.19</td>
    </tr>
    <tr>
      <td align="center">DKD</td>
      <td align="center">72.87</td>
      <td align="center">92.95</td>
      <td align="center">+2.46</td>
      <td align="center">12.11</td>
    </tr>
    <tr>
      <td align="center">CTKD</td>
      <td align="center">72.39</td>
      <td align="center">93.08</td>
      <td align="center">+1.98</td>
      <td align="center">12.82</td>
    </tr>
    <tr>
      <td align="center">LSKD</td>
      <td align="center">72.90</td>
      <td align="center">93.12</td>
      <td align="center">+2.49</td>
      <td align="center">12.41</td>
    </tr>
    <tr>
      <td align="center">RLD</td>
      <td align="center">72.41</td>
      <td align="center"><strong>93.15</strong></td>
      <td align="center">+2.00</td>
      <td align="center">10.35</td>
    </tr>
    <tr>
      <td align="center">GDKD</td>
      <td align="center"><strong>73.37</strong></td>
      <td align="center">93.10</td>
      <td align="center"><strong>+2.96</strong></td>
      <td align="center">12.04</td>
    </tr>
    <tr>
      <td align="center" valign="middle" rowspan="4"><strong>Feature</strong></td>
      <td align="center">FitNet</td>
      <td align="center">72.15</td>
      <td align="center">92.56</td>
      <td align="center">+1.74</td>
      <td align="center">13.46</td>
    </tr>
    <tr>
      <td align="center">AT</td>
      <td align="center">71.72</td>
      <td align="center">92.67</td>
      <td align="center">+1.31</td>
      <td align="center">9.38</td>
    </tr>
    <tr>
      <td align="center">NST</td>
      <td align="center">71.34</td>
      <td align="center">92.13</td>
      <td align="center">+0.93</td>
      <td align="center"><strong>8.10</strong></td>
    </tr>
    <tr>
      <td align="center">ReviewKD</td>
      <td align="center">72.75</td>
      <td align="center">92.75</td>
      <td align="center">+2.34</td>
      <td align="center">8.79</td>
    </tr>
    <tr>
      <td align="center" valign="middle" rowspan="3"><strong>Relation</strong></td>
      <td align="center">SP</td>
      <td align="center">72.56</td>
      <td align="center">92.95</td>
      <td align="center">+2.15</td>
      <td align="center">8.34</td>
    </tr>
    <tr>
      <td align="center">RKD</td>
      <td align="center">71.24</td>
      <td align="center">92.76</td>
      <td align="center">+0.83</td>
      <td align="center">9.80</td>
    </tr>
    <tr>
      <td align="center">DIST</td>
      <td align="center">73.04</td>
      <td align="center">93.03</td>
      <td align="center">+2.63</td>
      <td align="center">13.23</td>
    </tr>
  </tbody>
</table>

**Bold** marks the best result among the distillation methods. ↑ Higher is better; ↓ lower is better. ECE is the expected calibration error, expressed as a percentage.

All 13 methods improve upon the Vanilla baseline in this experiment. GDKD achieves the highest student Top-1 accuracy; ReviewKD and DIST lead their respective categories.

> All reported results are from a **single run with seed 18**. They describe this implementation and experimental setup, rather than a universal ranking or an exact reproduction of the original papers. No multi-seed uncertainty or statistical significance is claimed.

### Deployment Cost

![Deployment cost of the teacher, Vanilla student, and GDKD student](sec/deployment.png)

<table align="center">
  <thead>
    <tr>
      <th align="center">Model</th>
      <th align="center">Top-1<br>(%)</th>
      <th align="center">Parameters<br>(M)</th>
      <th align="center">MACs<br>(M)</th>
      <th align="center">Checkpoint<br>(MiB)</th>
      <th align="center">Latency<br>(ms)</th>
      <th align="center">Throughput<br>(images/s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Teacher ResNet-110</td>
      <td align="center">73.47</td>
      <td align="center">1.734</td>
      <td align="center">252.89</td>
      <td align="center">6.81</td>
      <td align="center">8.061</td>
      <td align="center">3740</td>
    </tr>
    <tr>
      <td align="center">Vanilla ResNet-32</td>
      <td align="center">70.41</td>
      <td align="center">0.470</td>
      <td align="center">68.87</td>
      <td align="center">1.85</td>
      <td align="center">2.232</td>
      <td align="center">13400</td>
    </tr>
    <tr>
      <td align="center">GDKD ResNet-32</td>
      <td align="center">73.37</td>
      <td align="center">0.470</td>
      <td align="center">68.87</td>
      <td align="center">1.85</td>
      <td align="center">2.271</td>
      <td align="center">12598</td>
    </tr>
  </tbody>
</table>

Latency is measured at batch size 1; throughput is measured at batch size 32.

The student reduces parameter count by approximately **72.9%** and MACs by **72.8%** relative to the teacher. Only the student network is used at inference time; the teacher and auxiliary training modules are excluded.

Latency was measured on an **NVIDIA GeForce RTX 3090 with PyTorch 2.0.1+cu117**, using the median device inference time after warm-up, excluding data loading and preprocessing. Vanilla and distilled students share the same architecture, so small latency differences between them should not be interpreted as architectural speedups. MACs count convolutional and linear layers only; the implementation reports FLOPs as 2 × MACs.

### Teacher Capacity

![Effect of teacher depth on student accuracy and distillation gain](sec/teacher_capacity.png)

With the student fixed to **ResNet-32**, teacher depth varies across **44, 56, and 110**. A deeper teacher does not consistently produce a better distilled student: classical KD reaches 72.93% with ResNet-56 and 72.53% with ResNet-110 in this run. Teacher capacity and the distillation objective should therefore be considered together.

### Student Capacity

![Effect of student depth on accuracy and distillation gain](sec/student_capacity.png)

With the teacher fixed to **ResNet-110**, student depth varies across **14, 20, 32, and 56**. Each distillation gain is computed against the Vanilla baseline of the **same student depth**, separating the benefit of distillation from changes in model capacity. Lines connect measured configurations only.

### KD Hyperparameter Sensitivity

![Single-factor sweeps of KD temperature and loss weight](sec/kd_sensitivity.png)

The temperature sweep fixes **α = 0.5**, while the loss-weight sweep fixes **T = 4**. Solid lines show validation accuracy; dashed lines show test accuracy for the corresponding validation-selected checkpoints. Outlined markers identify the best validation result in each sweep. Hyperparameters should be selected using validation performance. These separate sweeps do not establish an optimal joint combination of temperature and loss weight.

## Getting Started

### 1. Clone the KD-Benchmark repository

```bash
git clone https://github.com/friay/KD-Benchmark.git
cd KD-Benchmark
```
### 2. Prepare CIFAR-100

```bash
python download_data.py
```
The dataset is split into **45,000 training**, **5,000 validation**, and **10,000 test** images. A fixed stratified split is shared across training seeds. Training scripts read local data and do not download it automatically.

### 3. Train the Teacher

```bash
python train_teacher.py --model resnet110 --seed 18 --device cuda
```

The default teacher checkpoint is saved to:

```text
runs/teachers/resnet110/seed18/best.pth
```

### 4. Train Students

```bash
# Supervised student baseline; no teacher required
python train_student.py --methods vanilla --seed 18 --device cuda

# Classical knowledge distillation
python train_student.py --methods kd --seed 18 --device cuda

# A selection of methods
python train_student.py --methods at rkd dkd --seed 18 --device cuda

# All 13 distillation methods; excludes the Vanilla baseline
python train_student.py --methods all --seed 18 --device cuda
```
The default teacher–student pair is ResNet-110 → ResNet-32. Use `--teacher` and `--student` to change depths, or `--teacher-ckpt PATH` to provide a teacher checkpoint in this project's format. The teacher depth and seed must match the student experiment. Teacher training is a separate step and is never started automatically by student training.

### 5. Evaluate a Checkpoint

```bash
python evaluate.py --checkpoint runs/students/resnet32/from_resnet110/kd/T4_a0.5/seed18/best.pth --device cuda
```

### 6. Generate Reports and Figures

After training, aggregate the run outputs into CSV files and generate plots:

```bash
python visualize.py --runs runs --out results
python visualize_paper.py --results results --out results_paper
```

The second command reads the generated CSV files and exports PNG and PDF figures. 

## Extended Experiments

### Capacity Study

Train the additional teachers first; the main ResNet-110 checkpoint can be reused:

```bash
python train_teacher.py --model resnet44 --seed 18 --device cuda
python train_teacher.py --model resnet56 --seed 18 --device cuda
python extensions.py --experiment capacity --seed 18 --device cuda
```

The default methods are KD, AT, RKD, and DKD. Select a different subset with `--methods kd at dkd`.

- **Teacher capacity:** ResNet-44 / 56 / 110 → ResNet-32.
- **Student capacity:** ResNet-110 → ResNet-14 / 20 / 32 / 56.
- Each student depth includes its own Vanilla baseline. Completed matching configurations are reused.

### Temperature and Loss Weight

```bash
python extensions.py --experiment sensitivity --seed 18 --device cuda

# Run one custom classical KD configuration
python train_student.py --methods kd --temperature 8 --alpha 0.5 --seed 18 --device cuda
```

The sensitivity study uses classical KD with ResNet-110 → ResNet-32:

| Sweep | Values | Fixed Parameter |
|:---:|:---:|:---:|
| Temperature T | 1, 2, 4, 6, 8, 16 | α = 0.5 |
| Loss weight α | 0, 0.1, 0.3, 0.5, 0.7, 0.9, 1 | T = 4 |

The α = 0 configuration reuses the Vanilla baseline. `--experiment all` runs both extension studies; run the main comparison separately through `train_student.py`.

## Repository Structure

```text
KD-Benchmark/
├── kdbench/                  # Models, data, training, metrics, and distillation methods
├── data/                     # Existing repository data directory
├── sec/                      # Selected figures displayed in this README
├── download_data.py          # Download and check CIFAR-100
├── train_teacher.py          # Train a standalone teacher
├── train_student.py          # Train Vanilla or distilled students
├── extensions.py             # Capacity and hyperparameter experiments
├── evaluate.py               # Evaluate a trained checkpoint
├── visualize.py              # Aggregate run outputs and generate plots
├── visualize_paper.py        # Generate publication-style figures from CSVs
└── README.md
```

## Acknowledgments

**This project is the course project of lightweight deep learning.**
(๑•̀ㅂ•́)و✧

