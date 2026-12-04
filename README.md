# KD-Benchmark

| Category | CLI Method | Year | Principle & Implementation Description | Reference |
|---|---|---:|---|---|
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

![](src/fig01_main_comparison.png)

Clone the KD-Benchmark repository:

```bash
git clone https://github.com/friay/KD-Benchmark.git
```
