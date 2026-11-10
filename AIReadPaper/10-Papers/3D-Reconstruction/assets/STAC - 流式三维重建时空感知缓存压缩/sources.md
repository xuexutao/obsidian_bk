# Sources

| 本地文件 | 材料类型 | 原始来源 | 论文/代码位置 | 获取日期 | 用途 |
|---|---|---|---|---|---|
| `sources/paper.pdf` | 官方论文与补充材料 PDF | https://arxiv.org/pdf/2603.20284 | arXiv v2，正文 pp.1–10，附录 pp.11–17 | 2026-11-10 | 精读主来源、公式与实验核对 |
| `figures/01-runtime-memory-scaling.png` | 论文图完整裁剪 | https://arxiv.org/pdf/2603.20284 | Figure 1，PDF p.1 | 2026-11-10 | 说明全缓存与 STAC 的运行时/缓存增长 |
| `figures/02-spatiotemporal-attention-sparsity.png` | 论文图完整裁剪 | https://arxiv.org/pdf/2603.20284 | Figure 2，PDF p.3 | 2026-11-10 | 说明空间、参考、地标和相机注意力头 |
| `figures/03-stac-framework.png` | 论文图完整裁剪 | https://arxiv.org/pdf/2603.20284 | Figure 3，PDF p.5 | 2026-11-10 | STAC 总体框架与三模块数据流 |
| `figures/04-qualitative-reconstruction.png` | 论文图完整裁剪 | https://arxiv.org/pdf/2603.20284 | Figure 4，PDF p.7 | 2026-11-10 | 7-Scenes / NRGBD 定性重建对比 |
| `figures/05-main-reconstruction-table.png` | 论文表完整裁剪 | https://arxiv.org/pdf/2603.20284 | Table 1，PDF p.7 | 2026-11-10 | 主重建质量、内存和 FPS 对比 |
| `figures/06-voxel-cache-similarity.png` | 论文图完整裁剪 | https://arxiv.org/pdf/2603.20284 | Figures 6–8，PDF p.13 | 2026-11-10 | 体素内、跨体素与逐层相似度证据 |
| `figures/07-long-stream-behavior.png` | 论文图完整裁剪 | https://arxiv.org/pdf/2603.20284 | Figure 10，PDF p.17 | 2026-11-10 | 1500 帧长流的时延、内存与活跃体素 |
| `sources/stream3r-config.json` | 官方权重配置 | https://huggingface.co/yslan/STream3R/resolve/main/config.json | 根目录 `config.json` | 2026-11-10 | 核对 img_size=518、patch_size=14、embed_dim=1024 |
| `sources/streamvggt-config.json` | 官方权重配置 | https://huggingface.co/lch01/StreamVGGT/resolve/main/config.json | 根目录 `config.json` | 2026-11-10 | 核对 img_size=518、patch_size=14、embed_dim=1024 |

## 官方页面与代码

| 材料 | URL | 核对内容 |
|---|---|---|
| arXiv 摘要页 | https://arxiv.org/abs/2603.20284 | 标题、作者、v2 日期、CVPR 2026、DOI |
| 项目页 | https://stac-3r.github.io/ | CVPR 2026 Highlight、方法概览、结果展示 |
| 官方代码仓库 | https://github.com/Rainzor/STAC | 代码、安装、评测脚本、MIT License |
| CVF 论文页 | https://openaccess.thecvf.com/content/CVPR2026/html/Wang_STAC_Plug-and-Play_Spatio-Temporal_Aware_Cache_Compression_for_Streaming_3D_Reconstruction_CVPR_2026_paper.html | CVPR 2026 正式发表信息 |
| STream3R 权重 | https://huggingface.co/yslan/STream3R | `model.safetensors` 4,762,545,592 bytes |
| StreamVGGT 权重 | https://huggingface.co/lch01/StreamVGGT | `model.safetensors` 5,026,367,224 bytes；另有 `checkpoints.pth` |
| 评测数据 | https://huggingface.co/datasets/yslan/pointmap_regression_evalsets | 官方 README 推荐的预处理评测集 |

## 代码版本

- 仓库：`https://github.com/Rainzor/STAC`
- 核对 commit：`fd7e718597cf9963de85c8fffae32a698e8619f5`
- commit 时间：2026-06-15T08:29:30Z
- License：MIT
- 开源范围：推理、三类评测脚本、Causal-VGGT adapter、Python/Triton 实现、`attn-cuda` 与 `merger-cuda` 自定义扩展；STAC 本身不需要额外训练，backbone 权重另行下载。

## 人工回读的主要代码文件

- `README.md`
- `main.py`
- `model_wrapper.py`
- `stream_session.py`
- `causalvggt/models/vggt.py`
- `causalvggt/models/aggregator.py`
- `causalvggt/layers/attention.py`
- `causalvggt/heads/camera_head.py`
- `causalvggt/heads/dpt_head.py`
- `stac/kv_manager.py`
- `stac/h2o.py`
- `stac/stac_voxel.py`
- `stac/voxel.py`
- `stac/merger.py`
- `stac/allocator.py`
- `merger-cuda/README.md`
- `merger-cuda/csrc/kernels/merger_kernels.cu`
- `merger-cuda/csrc/kernels/merger_pipeline.cu`
- `merger-cuda/csrc/merger_wrapper.cu`
- `eval/long_recon/launch.py`
- `eval/cam_pose/launch.py`
- `eval/video_depth/launch.py`

## 核查说明

- 本笔记的论文数字均回查 arXiv v2 PDF；代码行为以以上 commit 为准。
- 代码级形状采用论文重建评测的 `518×392` 输入与 `mode=stac` 推荐配置计算；通用 `main.py --size 518` 会保持输入宽高比，token 数可能变化。
- 代码静态审计中的内存数字是由已公开 shape、dtype 和容量推导，未冒充 GPU 实测；论文表中的内存/FPS 沿用作者实测。
- 补充材料已内嵌在同一 PDF 的 Appendix A–C，无独立 supplementary 文件。
