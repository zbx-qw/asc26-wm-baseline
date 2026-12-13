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

在 A100 PCIe 40 GB 上运行 `unitree_g1_pack_camera/case1`，11 轮共 176 帧，512×320，8 fps。
两组都开启 TF32，使用相同权重、seed 123 和官方输入。

| YAML 归一化统计来源 | 耗时 | 官方 PSNR |
|---|---:|---:|
| 上游 examples（推荐） | 570.738 s | **42.4330 dB** |
| ASC case1 汇总目录 wm_data_root | 557.010 s | 18.3617 dB |

**仅首个样例已验证超过 25 dB。** 原始低分可以在同型号 GPU 上通过切换统计目录复现。
[实验记录](results/baseline_case1.md)保留了首次失败的逐轮数据。

## 复现

首次部署在本仓库执行 `bash deploy/setup_baseline.sh`。已有环境无需重装，重跑安装脚本会替换样例目录。
检查 `configs/inference/world_model_interaction.yaml` 的 `data.params.test.params.data_dir`，将旧值
`/mnt/data/zj/asc26/wm_data_root` 改为 `/mnt/data/zj/asc26/unifolm-world-model-action/examples/world_model_interaction_prompts`。
官方脚本的 `--prompt_dir` 继续指向 ASC 样例。运行前请保留需要的旧输出。

```bash
source /mnt/data/zj/asc26/miniconda3/etc/profile.d/conda.sh
conda activate asc26-worldmodel
cd /mnt/data/zj/asc26/unifolm-world-model-action
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME=/mnt/data/zj/asc26/hf_cache HF_HUB_OFFLINE=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
case_dir=unitree_g1_pack_camera/case1
bash -o pipefail "$case_dir/run_world_model_interaction.sh" &&
python psnr_score_for_challenge.py \
    --gt_video "$case_dir/unitree_g1_pack_camera_case1.mp4" \
    --pred_video "$case_dir/output/inference/0_full_fs6.mp4" \
    --output_file "$case_dir/psnr_result.json"
```

## 修改说明

对官方源码的唯一修改是 `configs/inference/world_model_interaction.yaml` 的 `data_dir`（比赛规则允许）。完整 diff 见 `deploy/modifications.diff`。所有 `run_world_model_interaction.sh`、输入数据、参考视频均未改动。
