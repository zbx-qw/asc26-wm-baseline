# Baseline — unitree_g1_pack_camera / case1

## 运行配置

- 官方脚本：`unitree_g1_pack_camera/case1/run_world_model_interaction.sh`（未修改）
- GPU：NVIDIA A100-PCIE-40GB（`CUDA_VISIBLE_DEVICES=0`，`CUDA_DEVICE_ORDER=PCI_BUS_ID`）
- 模型：`unifolm_wma_dual.ckpt`，16,719,237,688 字节，SHA256 `f5c5202b41bbda777e2a861104a8886e9c2b0cd981d496a8bffaa67e0149c7ef`
- 推理参数：320×512，16 帧/轮，11 轮，DDIM 50 步，seed 123（全部为官方默认）

## 2026-12-13 复测

两组都设置 `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`，输出均为 176 帧。对照组仅在脚本副本中改用 GPU 4，并将 YAML 的统计目录切回旧值。

| data_dir | A100 编号 | real | PSNR |
|---|---:|---:|---:|
| 上游 examples/world_model_interaction_prompts | 0 | 570.738 s | 42.43298691492751 dB |
| wm_data_root | 4 | 557.010 s | 18.361665323049646 dB |

两套 stats.safetensors 的动作和状态最小值、最大值不同，会影响 min_max 归一化。
本次实验固定了 TF32 设置，无法单独量化 TF32 的影响。[评分文件](psnr_result.json)对应第一行。

## 首次运行（旧配置，以下均为历史数据）

| 项目 | 值 |
|---|---|
| real time | 929.406 s |
| user time | 12,696.494 s（211m36s） |
| sys time | 82.137 s |
| 迭代耗时 | 14m12s / 11 轮，约 77.50 s/轮 |
| 输出视频 | `output/inference/0_full_fs6.mp4`，176 帧，8 fps，320×512 |
| PSNR | **18.3697 dB** |
| 峰值显存 | 约 30 GB |

## 逐轮 PSNR（对官方参考视频）

| 轮次 | PSNR (dB) |
|---|---|
| 0 | 27.92 |
| 1 | 26.57 |
| 2 | 21.27 |
| 3 | 19.72 |
| 4 | 16.55 |
| 5 | 15.23 |
| 6 | 14.61 |
| 7 | 13.97 |
| 8 | 13.56 |
| 9 | 13.80 |
| 10 | 13.70 |

逐帧前 10 帧：49.36, 31.75, 24.64, 18.88, 21.82, 26.35, 24.76, 22.06, 26.36, 27.13 dB。

## 排查记录

1. 首帧 49.36 dB，首帧接近参考图，但无法据此验证归一化配置。
2. 第 0 轮平均 27.92 dB，后续整体下降，属于自回归误差累积。
3. 关闭 TF32 后旧配置首轮仍为 27.91 dB。单轮对照无法判断完整 11 轮的精度差异。
