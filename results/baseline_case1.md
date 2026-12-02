# Baseline — unitree_g1_pack_camera / case1

## 运行配置

- 官方脚本：`unitree_g1_pack_camera/case1/run_world_model_interaction.sh`（未修改）
- GPU：NVIDIA A100-PCIE-40GB（`CUDA_VISIBLE_DEVICES=0`，`CUDA_DEVICE_ORDER=PCI_BUS_ID`）
- 模型：`unifolm_wma_dual.ckpt`，16,719,237,688 字节，SHA256 `f5c5202b41bbda777e2a861104a8886e9c2b0cd981d496a8bffaa67e0149c7ef`
- 推理参数：320×512，16 帧/轮，11 轮，DDIM 50 步，seed 123（全部为官方默认）

## 结果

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

1. 首帧 49.36 dB，说明初始图像、权重、数据路径正确。
2. 第 0 轮平均 27.92 dB，之后单调下降，属于自回归误差累积。
3. 关闭 TF32 单轮诊断（`NVIDIA_TF32_OVERRIDE=0`，`--n_iter 1`，输出到 `/tmp/diag_tf32off`）：27.91 dB；与默认输出相差 47.16 dB。**TF32 不是原因**。
4. 官方源码未修改；`git status` 仅 `configs/inference/world_model_interaction.yaml` 的 `data_dir` 一行。

## 结论

- A100 上该 Baseline 单样本耗时 **929.406 s**，可作为本机优化实验的对照基线。
- PSNR 18.3697 dB **低于 25**，不能用于正式提交；需在 ASC 官方 AMD W7900D 平台复现有效 Baseline。
