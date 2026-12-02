# ASC26 Problem 3 — UnifoLM-WMA-0 Baseline Deployment

ASC26 预赛第三题 **Embodied World Model Optimization** 的 Baseline 环境部署与首个 Case 复现记录。

> 本仓库只包含部署脚本、环境记录和 Baseline 结果，**不包含**模型权重（16.72 GB）、ASC 官方测试数据或完整上游源码。
> 这不是官方提交材料。

## 机器与环境

| 项目 | 配置 |
|---|---|
| 服务器 | Ubuntu 24.04.1 LTS，2 × Intel Xeon Platinum 8452Y（72C/144T），2.0 TiB RAM |
| GPU | 2 × NVIDIA A100-PCIE-40GB + 4 × RTX 4080 16GB；驱动 560.35.03 |
| Python | 3.10.18（conda env `asc26-worldmodel`） |
| PyTorch | 2.3.1+cu121 / torchvision 0.18.1 / xformers 0.0.27 |
| 其他关键依赖 | transformers 4.40.1, diffusers 0.30.2, open-clip-torch 2.22.0, decord 0.6.0, TensorFlow 2.15.0, pinocchio 3.2.0, FFmpeg 7.1.1 |

上游源码：`unitreerobotics/unifolm-world-model-action` @ `3e198de68de55f93f24b3ad623dd499390aaee45`
（子模块 `kvablack/dlimp` @ `5edaa4691567873d495633f2708982b42edf1972`）。

## 仓库内容

```
.
├── README.md
├── deploy/
│   ├── ENVIRONMENT.md              # 完整环境与部署记录
│   ├── setup_baseline.sh           # 可复现安装脚本
│   ├── precheck.sh                 # 环境预检脚本
│   ├── precheck.log                # 预检输出
│   ├── requirements-baseline.txt   # pip freeze
│   ├── conda-packages-baseline.txt # conda list --export
│   ├── modifications.diff          # 对官方源码的唯一修改
│   ├── constraints.txt
│   ├── setup.log                   # 安装日志汇总
│   └── git-baseline.txt
└── results/
    ├── baseline_case1.md           # 首个 Case 的 Baseline 记录
    └── psnr_result.json            # 官方 PSNR 脚本输出
```

## Baseline 结果（case1）

场景：`unitree_g1_pack_camera / case1`，官方运行脚本原样执行，未做任何优化。

| 指标 | 值 |
|---|---|
| 推理墙钟时间（real） | **929.406 s（15m29.4s）** |
| 轮数 | 11（`--n_iter 11`） |
| 输出 | 176 帧，320×512，8 fps |
| PSNR vs 官方参考视频 | **18.3697 dB（< 25）** |
| GPU | A100-PCIE-40GB，推理峰值显存约 30 GB |

逐轮 PSNR：27.92 → 26.57 → 21.27 → 19.72 → 16.55 → 15.23 → 14.61 → 13.97 → 13.56 → 13.80 → 13.70 dB。

### 关于 PSNR 未达标的说明

- 第 0 轮 27.92 dB，首帧 49.36 dB，说明输入、权重和运行流程正确；误差从第一帧生成后开始累积，11 轮自回归后降到 13.7 dB。
- 关闭 TF32 做单轮对照：27.91 dB，与默认 27.92 dB 基本一致，**TF32 不是原因**。
- 最可能原因：官方参考视频在 **AMD W7900D / ROCm** 平台生成，扩散模型初始噪声与算子数值在不同 GPU 架构上不同，跨平台无法复现。
- 因此 **A100 上的 PSNR 不能作为提交依据**；有效 Baseline 应在 ASC 官方 W7900D 远程平台运行。

## 复现

```bash
bash deploy/setup_baseline.sh
source /mnt/data/zj/asc26/miniconda3/etc/profile.d/conda.sh
conda activate asc26-worldmodel
cd /mnt/data/zj/asc26/unifolm-world-model-action
bash unitree_g1_pack_camera/case1/run_world_model_interaction.sh
```

## 修改说明

对官方源码的唯一修改是 `configs/inference/world_model_interaction.yaml` 的 `data_dir`（比赛规则允许）。完整 diff 见 `deploy/modifications.diff`。所有 `run_world_model_interaction.sh`、输入数据、参考视频均未改动。
