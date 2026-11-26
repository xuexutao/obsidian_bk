# Sources

论文：**On-Policy Codec Distillation for Efficient All-in-One Video Generation**（arXiv:2611.31184v1）。

| 本地文件 | 材料类型 | 原始来源 | 论文位置 / 版本 | 获取日期 | 用途 |
|---|---|---|---|---|---|
| `sources/paper.pdf` | 官方论文 PDF（含 Supplementary Material） | https://arxiv.org/pdf/2611.31184v1 | arXiv v1，30 页 | 2026-11-26 | 精读主来源、公式与实验核对 |
| `figures/01-teaser-overview.png` | 总览 / teaser | https://arxiv.org/pdf/2611.31184v1 | Figure 1，PDF p.1 | 2026-11-26 | 问题动机、16 类条件与跨模型扩展 |
| `figures/02-codec-signals-to-tokens.png` | Codec 信号到 Token | https://arxiv.org/pdf/2611.31184v1 | Figure 2，PDF p.3 | 2026-11-26 | 解释 I/P frame、motion vector、residual 与 Token 选择 |
| `figures/03-codecopsd-pipeline.png` | 方法总图 | https://arxiv.org/pdf/2611.31184v1 | Figure 3，PDF p.4 | 2026-11-26 | Codec pruning、DiT 条件序列与 OPSD 训练流程 |
| `figures/04-efficiency-memory.png` | 效率与显存结果 | https://arxiv.org/pdf/2611.31184v1 | Figure 4，PDF p.6 | 2026-11-26 | 去噪加速与 KV cache 节省 |
| `figures/05-rate-distortion.png` | 分条件率失真结果 | https://arxiv.org/pdf/2611.31184v1 | Figure 5，PDF p.7 | 2026-11-26 | 各类条件的无损可剪枝区间 |
| `figures/06-training-necessity-failures.png` | 训练必要性 / 失败案例 | https://arxiv.org/pdf/2611.31184v1 | Figure S5，PDF p.24（Supplement p.S12） | 2026-11-26 | 对比 Training-Free Codec 与 CodecOPSD |
| `sources/codec_gazer.yaml` | 官方 Codec pruning 配置快照 | https://github.com/Kiteretsu77/CodecOPSD/blob/2b2e7a824201ca77d02d67c98737ca76b209e985/src/codecopsd/configs/codec_gazer.yaml | commit `2b2e7a824201ca77d02d67c98737ca76b209e985` | 2026-11-26 | 阈值、priority drop、VLM pruning 与当前代码/论文差异 |
| `sources/minimax_h3_ref2va.yaml` | 官方 Ref2VA 推理配置快照 | https://github.com/Kiteretsu77/CodecOPSD/blob/2b2e7a824201ca77d02d67c98737ca76b209e985/src/codecopsd/configs/minimax_h3_ref2va.yaml | 同上 | 2026-11-26 | 默认尺寸、帧数、采样器、reference 预处理 |
| `sources/minimax_h3_ref2va_train.yaml` | 官方 Ref2VA 训练配置快照 | https://github.com/Kiteretsu77/CodecOPSD/blob/2b2e7a824201ca77d02d67c98737ca76b209e985/src/codecopsd/configs/minimax_h3_ref2va_train.yaml | 同上 | 2026-11-26 | LoRA、rollout、optimizer、batch 与显存配置 |
| `sources/hf_ref2va_config.json` | 官方 Hugging Face LoRA 元数据 | https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/main/config.json | 模型仓库 main；LoRA v1.0 | 2026-11-26 | 基座 revision、LoRA rank / targets / 文件名 |
| `sources/minimax_h3_transformer_config.json` | 官方基座 Transformer config | https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/42ed227ee7df40d41602854ae760620d6eb651fe/transformer_ref/config.json | LoRA 元数据锁定 revision `42ed227...` | 2026-11-26 | 50 blocks、56 heads、head dim 128、hidden 5376、FFN 14336、patch `(1,2,2)`、RoPE 参数 |

## 官方在线材料

| 材料 | URL | 用途 |
|---|---|---|
| arXiv 摘要页 | https://arxiv.org/abs/2611.31184 | 论文元数据 |
| arXiv HTML | https://arxiv.org/html/2611.31184v1 | 可检索正文与补充材料 |
| 项目主页 | https://kiteretsu77.github.io/CodecOPSD_website/ | 视频案例、极限设置与交互展示 |
| 官方代码仓库 | https://github.com/Kiteretsu77/CodecOPSD | 推理、Codec pruning、示例训练脚本与 Demo |
| Ref2VA LoRA | https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA | 官方权重与模型卡 |
| H3-Image LoRA | https://huggingface.co/HikariDawn/CodecOPSD-H3-Image | 官方权重与模型卡 |

## 代码核查记录

- 仓库：`https://github.com/Kiteretsu77/CodecOPSD`
- 核查 commit：`2b2e7a824201ca77d02d67c98737ca76b209e985`
- commit 时间：2026-11-25 10:00:46 -0500
- 许可证：代码允许研究使用、修改与分享；商业使用需另行取得许可。模型与 LoRA 受 MiniMax Community License 约束。
- 主要阅读文件：
  - `README.md`
  - `docs/codec_pruning.md`
  - `docs/mask_settings.md`
  - `docs/training.md`
  - `src/codecopsd/codec_gazer/codec.py`
  - `src/codecopsd/configs/codec_gazer.yaml`
  - `src/codecopsd/configs/minimax_h3_ref2va.yaml`
  - `src/codecopsd/configs/minimax_h3_ref2va_train.yaml`
  - `src/codecopsd/pipelines/minimax_h3_ref2va/pipeline_minimax_h3_ref2va.py`
  - `src/codecopsd/pipelines/minimax_h3_ref2va/vlm_drop.py`
  - `src/codecopsd/models/transformers/transformer_minimax_h3.py`
  - `scripts/train_minimax_h3_ref2va.py`
  - `scripts/train_minimax_h3_image.py`

## 溯源说明

- 六张本地图均从官方 PDF 以 300 DPI 完整裁剪，并保留原图图注；未使用 PDF 内嵌碎片。
- 论文主张、论文补充材料、当前仓库代码与本文推断在精读笔记中分别标注。
- 当前仓库 `README.md` 与 `docs/training.md` 明示训练代码/指南仍在验证，且示例训练脚本并非生成已发布 LoRA 的原始训练代码；精读中的复现判断据此保留不确定性。
