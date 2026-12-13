# ASC26 第三题 UnifoLM-WMA-0 — Baseline 环境部署记录

- 部署日期：2026-12-02（服务器时间 UTC）
- 服务器：`10.1.3.1`（hostname `xeon4`），用户 `zj`
- 部署记录目录：`/mnt/data/zj/asc26/deploy-records/`
- 状态：已完成 A100 上的 pack_camera case1 复测，PSNR 为 42.4330 dB。

---

## 1. 机器硬件

| 项目 | 配置 |
|---|---|
| 主机名 | xeon4 |
| CPU | 2 × Intel Xeon Platinum 8452Y，36 核/路，共 72 核 / 144 线程 |
| 内存 | 2.0 TiB（部署时可用约 1.9 TiB） |
| GPU 0 | NVIDIA A100-PCIE-40GB（PCI `0000:16:00.0`，40960 MiB） |
| GPU 1–3 | NVIDIA GeForce RTX 4080 16GB（PCI 27:00 / 98:00 / A8:00） |
| GPU 4 | NVIDIA A100-PCIE-40GB（PCI `0000:B8:00.0`，40960 MiB） |
| GPU 5 | NVIDIA GeForce RTX 4080 16GB（PCI D8:00） |
| GPU 驱动 | 560.35.03（系统 CUDA 12.6，`nvcc` 12.6.77） |
| 系统盘 | `/` 876 GB，已用 91%，剩余约 78 GB |
| 数据盘 | `/mnt/data` 29 TB，已用 93%，剩余约 2.1 TB（本项目全部大文件在此） |
| 权限 | 普通用户，无免密 sudo；所有软件均为用户级安装，未修改系统驱动/系统 Python |

## 2. 软件环境

| 项目 | 版本 / 路径 |
|---|---|
| 操作系统 | Ubuntu 24.04.1 LTS，内核 6.8.0-111-generic，x86_64，glibc 2.39 |
| Conda | Miniconda 25.1.1，`/mnt/data/zj/asc26/miniconda3` |
| Conda 环境 | `asc26-worldmodel`，Python **3.10.18** |
| PyTorch | **2.3.1+cu121** |
| torchvision | 0.18.1+cu121 |
| xformers | 0.0.27 |
| pinocchio | 3.2.0（conda-forge） |
| FFmpeg | 7.1.1（conda-forge，含 ffprobe） |
| transformers | 4.40.1 |
| diffusers | 0.30.2 |
| accelerate | 1.7.0 |
| open-clip-torch | 2.22.0 |
| pytorch-lightning | 1.9.3 |
| TensorFlow | 2.15.0（dlimp 固定要求） |
| tensorflow-graphics | 2021.12.3 |
| tensorflow-addons | 0.23.0 |
| decord | 0.6.0 |
| numpy / pandas | 1.24.2 / 2.0.0 |
| protobuf | 3.20.3 |
| pillow | 9.5.0 |
| opencv-python | 4.10.0.84 |
| moviepy / av | 1.0.3 / 12.3.0 |
| huggingface-hub | 0.36.2 |
| safetensors / h5py | 0.8.0 / 3.16.0 |
| setuptools | 65.6.3（项目固定） |
| dlimp | editable，`external/dlimp`（上游固定 commit `5edaa469…`） |
| unifolm_wma | editable，项目根目录 |

完整 `pip freeze` 见同目录 `requirements-baseline.txt`。

## 3. 项目与数据绝对路径

| 内容 | 绝对路径 |
|---|---|
| 项目根目录 | `/mnt/data/zj/asc26/unifolm-world-model-action` |
| 模型权重 | `/mnt/data/zj/asc26/unifolm-world-model-action/ckpts/unifolm_wma_dual.ckpt` |
| ASC 原始数据仓库（未改动） | `/mnt/data/zj/asc26/asc26-repo` |
| 归一化统计根（YAML 的 data_dir） | `/mnt/data/zj/asc26/unifolm-world-model-action/examples/world_model_interaction_prompts` |
| 5 场景 20 Case（项目根内） | `/mnt/data/zj/asc26/unifolm-world-model-action/unitree_*` |
| HF 缓存（OpenCLIP） | `/mnt/data/zj/asc26/hf_cache` |
| Conda | `/mnt/data/zj/asc26/miniconda3` |
| 部署记录 | `/mnt/data/zj/asc26/deploy-records` |

## 4. 上游来源与版本

| 来源 | 版本 / commit |
|---|---|
| unifolm-world-model-action | `main` @ `3e198de68de55f93f24b3ad623dd499390aaee45`（2026-03-18） |
| dlimp 子模块 | 官方固定 commit `5edaa4691567873d495633f2708982b42edf1972` |
| ASC26 官方数据仓库 | `ASC26-Embodied-World-Model-Optimization` `main` @ `ca15cc593b17e1c2874c36c209b9e526d53484b4`（2026-01-12） |
| 本地 Git 基线 | `76101f7`（pristine upstream snapshot，用于 diff 对照） |

说明：GitHub 直连速度约 25 KB/s，因此源码与 ASC 数据采用官方仓库对应 commit 的归档 tarball（经 `gh-proxy.com`），解压后 `git init` 建立本地基线；内容与对应 commit 一致。

## 5. 模型权重

| 项目 | 内容 |
|---|---|
| 官方仓库 | `unitreerobotics/UnifoLM-WMA-0-Dual`，revision `88e73c19d72bead94da3d7fc2433ade6d468167c` |
| 文件 | `unifolm_wma_dual.ckpt` |
| 大小 | 16,719,237,688 字节（16.72 GB） |
| SHA256 | `f5c5202b41bbda777e2a861104a8886e9c2b0cd981d496a8bffaa67e0149c7ef` |
| 实际下载源 | ModelScope 镜像（与 HF 文件同尺寸，SHA256 与 HF LFS 值一致） |
| 完整性 | `sha256sum` 通过；zip 中央目录 `testzip()` 通过；`torch.load` + `strict=True` 加载通过 |

**OpenCLIP ViT-H-14 权重**（模型初始化时由 open_clip 隐式加载）：

| 项目 | 内容 |
|---|---|
| 模型 | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` |
| 文件 / 大小 | `open_clip_pytorch_model.bin` / 3,944,692,325 字节 |
| SHA256 | `9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4` |
| HF commit | `1c2b8495b28150b8a4922ee1c8edee224c284c0c` |
| 缓存位置 | `$HF_HOME/hub/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/` |
| 验证 | 在线与 `HF_HUB_OFFLINE=1` 两种方式均可从缓存解析；open_clip 离线加载 986M 参数成功 |

## 6. 测试数据

- 来源：ASC 官方仓库 `ASC-Competition/ASC26-Embodied-World-Model-Optimization`
- 5 个场景 × 4 个 case = **20 个 case，121 个文件**
- 已逐 case 校验：启动脚本、参考视频、CSV、初始帧 PNG、H5、`stats.safetensors` 全部存在且引用一致
- 每个数据集 4 个 case 的 `stats.safetensors` SHA256 完全一致
- 参考视频可被 decord 读取（case1 示例：176 帧、8 fps、320×512）
- H5 字段：`action (985,16)`、`observation.state (985,16)`，float32
- 官方 PSNR 脚本已复制到项目根：`psnr_score_for_challenge.py`

## 7. 配置修改（严格遵守规则）

**唯一修改的官方文件**：`configs/inference/world_model_interaction.yaml`

```diff
-        data_dir: '/path/to/unifolm-world-model-action/examples/world_model_interaction_prompts'
+        data_dir: '/mnt/data/zj/asc26/unifolm-world-model-action/examples/world_model_interaction_prompts'
```

- 未修改任何 `run_world_model_interaction.sh`（20 个脚本全部保持原样，仍为 `CUDA_VISIBLE_DEVICES=0`）
- 未修改官方输入文件、参考视频、CSV、H5、stats
- 未修改模型推理参数、采样步数、分辨率、精度
- 未实施任何性能优化
- `git status` 除该 YAML 外无源码改动；完整 diff 见 `modifications.diff`

### 关于 data_dir 的说明

`DataModuleFromConfig.setup()` 会实例化全部 5 个数据集，并从
`<data_dir>/<dataset>.csv` 与 `<data_dir>/transitions/<dataset>/meta_data/stats.safetensors`
读取归一化统计。保留上游 examples 中的 CSV 和统计文件。官方脚本通过
`--prompt_dir` 单独指定 ASC 的初始帧和动作输入。使用 ASC case1 的统计文件
会改变归一化范围，详见[对照结果](../results/baseline_case1.md)。

### 关于 GPU 选择（未改脚本）

该机器的 CUDA 默认枚举顺序把 RTX 4080 排在前面，而 `CUDA_VISIBLE_DEVICES=0` 在脚本中固定。
若使用默认顺序，device 0 会是 16 GB 的 4080，16.7 GB 权重无法放下。
部署时在 conda 环境激活脚本中设置：

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

使 CUDA device 0 对应 PCI 顺序第一块卡，即 **A100-40GB**，与 `nvidia-smi` 的 GPU 0 一致。
因此脚本中的 `CUDA_VISIBLE_DEVICES=0` 无需修改即可选中 A100。该变量不改变任何计算语义。

同时设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/mnt/data/zj/asc26/hf_cache
```

## 8. 安装过程摘要

1. 检测系统、GPU、驱动、磁盘、网络（HF 直连被重置，GitHub 直连很慢）。
2. 安装 Miniconda 到 `/mnt/data/zj/asc26/miniconda3`，`conda init bash`，关闭 base 自动激活。
3. 从 TUNA conda-forge 镜像创建 `asc26-worldmodel`：Python 3.10.18、pinocchio 3.2.0、ffmpeg 7.1.1。
4. 从 TUNA PyPI 镜像安装 torch 2.3.1 / torchvision 0.18.1（cu121）。
5. 预装 TensorFlow 2.15.0（避免 pip 为 `tensorflow-graphics` 回溯到 TF 2.16+ 与 numpy 冲突）。
6. 使用带约束的 `pip install -e .` 安装项目全部固定依赖。
7. 从固定 commit 安装 `external/dlimp`（editable）。
8. 下载 16.72 GB 模型权重（ModelScope 断点续传），校验 SHA256。
9. 下载 ASC 官方 20 case 数据，逐项校验。
10. 检查上游归一化统计文件，只修改 YAML 的 `data_dir`。
11. 预下载并缓存 OpenCLIP ViT-H-14 权重。
12. 建立 Git pristine 基线，便于后续 `git diff` 对照。
13. 执行环境自检并记录（见第 9 节）。

## 9. 预检结果

| 检查项 | 结果 |
|---|---|
| Python 来自指定环境 | ✅ `asc26-worldmodel`，3.10.18 |
| PyTorch 识别 GPU | ✅ 6 块，device 0 = A100-PCIE-40GB |
| GPU 矩阵乘法 | ✅ 1024×1024 结果有限 |
| xformers attention | ✅ `memory_efficient_attention` 运行成功 |
| 关键模块 import | ✅ torch/transformers/diffusers/decord/cv2/moviepy/pinocchio/tensorflow/dlimp/unifolm_wma/open_clip 等全部 OK |
| `pip check` | ⚠️ 仅 `decord 0.6.0 is not supported on this platform`（元数据平台标记问题，实际 import 与视频解码正常） |
| FFmpeg | ✅ 7.1.1 |
| H.264 视频写出/回读 | ✅ torchvision `write_video` + decord 回读 16 帧 |
| imageio mp4 写出 | ✅ |
| PSNR 脚本 | ✅ 对同一参考视频自测，`psnr = inf`，JSON 正常输出 |
| 模型实例化 | ✅ 4.18B 参数 |
| checkpoint 严格加载 | ✅ `strict=True` 通过 |
| 模型上卡 | ✅ A100，allocated 16.84 GB / reserved 17.06 GB |
| data.setup() | ✅ 5 个数据集全部加载 CSV + stats + normalizer |
| 第一个 case 输入 | ✅ 全部存在 |
| 20 个 case 文件 | ✅ 20/20 完整 |
| YAML data_dir | ✅ 指向 `/mnt/data/zj/asc26/unifolm-world-model-action/examples/world_model_interaction_prompts` |
| 20 个 run 脚本语法 | ✅ `bash -n` 全部通过 |

## 10. 已知问题与注意事项

1. **验证范围**：仅复测了 unitree_g1_pack_camera/case1。
2. **decord 的 pip check 警告**：不影响 import 与解码；已实测读取官方参考视频成功。
3. **TensorFlow 的 cuDNN/cuFFT 注册警告**：TF 与 PyTorch 同时加载 CUDA 库时的常见日志，不影响本项目推理（推理路径不使用 TF）。
4. **HF 直连不可用**：`huggingface.co` 连接被重置；已通过 `hf-mirror.com` / ModelScope 完成全部资源获取，并在环境中固定 `HF_ENDPOINT`。
5. **根分区仅剩约 78 GB**：所有大文件（conda、权重、数据）均放在 `/mnt/data`，未占用根分区。
6. **GPU 选择依赖环境变量**：必须在 `asc26-worldmodel` 环境中运行，激活脚本会设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`；否则默认顺序会把 4080 当作 device 0。
7. **权重精度**：checkpoint 为 fp32（≥16 bit），未做任何量化。

## 11. 复现

完整可复现脚本：`setup_baseline.sh`（同目录）。
安装日志：`setup.log`（同目录，含 pip/权重/OpenCLIP/预检输出）。
依赖快照：`requirements-baseline.txt`。

## 12. 产物统计

| 内容 | 大小 |
|---|---|
| 模型 checkpoint | 16.72 GB |
| OpenCLIP 权重 | 3.94 GB |
| Conda 环境 | 约 12 GB |
| ASC 数据（含副本） | 约 130 MB |
| 项目源码 + assets | 约 167 MB |

## 13. 运行方式

```bash
conda activate asc26-worldmodel
cd /mnt/data/zj/asc26/unifolm-world-model-action
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME=/mnt/data/zj/asc26/hf_cache HF_HUB_OFFLINE=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
bash unitree_g1_pack_camera/case1/run_world_model_interaction.sh
```

预期产物：`unitree_g1_pack_camera/case1/output/inference/0_full_fs6.mp4`
与 `unitree_g1_pack_camera/case1/output.log`。
