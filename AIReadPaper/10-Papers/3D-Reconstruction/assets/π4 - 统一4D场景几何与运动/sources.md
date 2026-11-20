# Sources

## 官方材料

| 本地文件 | 类型 | 原始来源 | 版本/位置 | 获取日期 | 用途 |
|---|---|---|---|---|---|
| `sources/paper.pdf` | 官方论文 PDF | https://arxiv.org/pdf/2611.23144v1 | arXiv v1，25 页 | 2026-11-20 | 精读主来源 |
| — | 项目页 | https://yyfz.github.io/pi4 | 交互式结果 | 2026-11-20 | 定性演示与项目链接 |
| — | 官方代码 | https://github.com/yyfz/Pi4 | commit `32dfbea9ce6268ea17446208a804710df9475c32` | 2026-11-20 | 固定推理模型与 viewer |
| — | 官方权重 | https://huggingface.co/yyfz233/Pi4 | `model.safetensors` | 2026-11-20 | 完整几何+运动权重 |
| `sources/inference.md` | 官方说明 | https://github.com/yyfz/Pi4/blob/main/docs/inference.md | commit 同上 | 2026-11-20 | tensor contract、时间/显存与长序列说明 |
| `sources/code-license.txt` | 代码许可证 | https://github.com/yyfz/Pi4/blob/main/LICENSE | CC BY-NC 4.0 | 2026-11-20 | 使用边界 |
| `sources/model-license.txt` | 权重许可证 | https://github.com/yyfz/Pi4/blob/main/LICENSE_MODEL | CC BY-NC 4.0 | 2026-11-20 | 使用边界 |

## 图表来源

| 本地文件 | 论文位置 | 原始来源 | 用途 |
|---|---|---|---|
| `figures/01-teaser.png` | Figure 1, p.1 | arXiv PDF | 多场景一次前向几何+运动 |
| `figures/02-architecture.png` | Figure 3, p.5 | arXiv PDF | 模型总体结构 |
| `figures/03-geometry-results.png` | Table 2, p.12 | arXiv PDF | 16 个几何 setting |
| `figures/04-large-scale-qualitative.png` | Figure 6, p.13 | arXiv PDF | 长序列定性重建 |
| `figures/05-long-sequence-table.png` | Table 3, p.13 | arXiv PDF | Oxford Spires 定量 |
| `figures/06-tracking-results.png` | Table 4, p.14 | arXiv PDF | single/multiview tracking |
| `figures/07-tracking-qualitative.png` | Figure 7, p.15 | arXiv PDF | 3D trajectory 一致性 |
| `figures/08-loop-ablation.png` | Figure 8, p.16 | arXiv PDF | loop/step conditioning |
| `figures/09-motion-parameterization.png` | Figure 10, p.17 | arXiv PDF | motion 表示对比 |
| `figures/10-refiner-diagnostic.png` | Figure 11, p.19 | arXiv PDF | refiner 负结果 |

图表均由官方 PDF 完整页面按 300 DPI 裁剪，保留题注、图例、坐标轴和关键数字，未使用 PDF 中的零散内嵌碎片。

## 代码审计

### 主要文件

- `pi4/models/pi4.py`：模型装配、严格 Safetensors 加载、输入检查、主 forward 与 3D lifting。
- `pi4/models/encoder.py`：18-block、1024-d patch-16 encoder，融合 layer 11/17。
- `pi4/models/decoder.py`：geometry 16-loop、motion 8-loop 与 Spatial AdaLN。
- `pi4/models/heads/point.py`：ray/log-depth/confidence。
- `pi4/models/heads/camera.py`：camera pose 与 SVD rotation projection。
- `pi4/models/heads/metric.py`：sequence-level metric scale。
- `pi4/models/refiner.py`：三轮 sparse 3D U-Net log-depth update。
- `pi4/models/heads/tracking.py`：RGB/motion feature、CPU staging、5-step iterative tracking。
- `pi4/models/heads/motion.py`：moving-object mask 与内置 Hiera/SAM2-style image encoder。
- `pi4/models/layers.py`：SDPA、RoPE、conv pyramid。
- `docs/inference.md`：完整 output contract 与 benchmarked memory/time。

### 开源范围结论

**官方发布了完整推理图与完整权重，但没有发布训练代码。** 仓库文档明确写明：`This repository contains one fixed inference model, not a configurable training framework.` 因此可验证论文的 architecture、inference tensor flow、parameter packaging、输出坐标和 demo；不能复现训练 data mixture、loss weighting、progressive stages 或 Table 2–5 的训练结果。

### 权重

Hugging Face 仓库主要文件：

- `model.safetensors`：1,995,767,812 bytes，F32，约 0.5B 参数；SHA256/LFS oid `fefacac1fb3d23d33c628c41f40d3ce3be98ca064c271948371805db7b5a0e69`。
- 无独立 config：模型结构硬编码在 `Pi4.__init__()`，strict load；无额外 DINOv3/SAM2 checkpoint 下载。

### 推荐运行环境

Linux x86-64、Python 3.11、NVIDIA GPU（BF16）、PyTorch 2.12.1 + CUDA 12.6、Triton 3.7.1、FlexGEMM commit `b2fadb29d41846c7981ade6801ffc689fae119cf`。Sparse refiner 强制 CUDA。

### 官方性能测量

A800 80GB、512×288、tracking enabled：25/50/75/150 帧的 forward time 为 4.1/8.6/14.1/48.7 s，峰值 4.13/5.22/7.26/12.03 GiB。750 帧用 expandable allocator 时 223.7 s、33.99 GiB；默认 allocator 50.24 GiB。以上排除权重加载和结果导出，先做 25-frame warm-up。

### 论文—代码差异与实现补充

1. 论文披露训练时 geometry loop $L\sim[8,16]$；推理代码固定 16，motion 固定 8。
2. “一次 forward”内部仍对 point/refiner、tracking CNN 和 state 做 frame chunks；tracker 将 feature/hidden/flow stage 到 CPU，但 temporal attention 仍覆盖完整序列。
3. 论文称 DINOv3 与 SAM encoder；发布代码直接内嵌相应结构并打包权重，不依赖外部模型下载。
4. `tracks_3d` 完全由 `tracks_2d + local_points + camera_poses + metric_scale` 解析构造，不存在独立 3D motion network。
5. 越界 track 设 NaN；visibility 单独返回，不对遮挡点插值。
6. Viewer 中 confidence threshold、motion dilation/erosion 和 point budget 都是显示后处理，不是模型预测或论文 metric。
7. `dynamic_mask` 是 sequence-level object motion，物体暂停时仍可为 positive。
8. 代码与权重均 CC BY-NC 4.0，不允许商业使用。
