# Sources

| 本地文件 | 材料类型 | 原始来源 | 论文位置 | 获取日期 | 用途 |
|---|---|---|---|---|---|
| `sources/paper.pdf` | 官方论文 PDF（arXiv v2） | https://arxiv.org/pdf/2611.31239v2 | 全文，含附录 | 2026-11-26 | 精读主来源、公式与实验核对 |
| `sources/arxiv-source.tar.gz` | 官方 arXiv TeX 源码包（v2） | https://arxiv.org/src/2611.31239v2 | 全文、表格与原始矢量图 | 2026-11-26 | 精确核对数字、图注与附录配置 |
| `figures/01-teaser.png` | 官方矢量图转 PNG | https://arxiv.org/src/2611.31239v2 | Figure 1，PDF p.1 | 2026-11-26 | 展示单图出发、持久 3D 记忆、跨房间长程漫游与回访一致性 |
| `figures/02-pipeline.png` | 官方矢量图转 PNG | https://arxiv.org/src/2611.31239v2 | Figure 2，PDF p.3 | 2026-11-26 | 总体 pipeline：布局规划、记忆渲染、视频生成与记忆回写闭环 |
| `figures/03-layout-planning.png` | 官方矢量图转 PNG | https://arxiv.org/src/2611.31239v2 | Figure 3，PDF p.4 | 2026-11-26 | VLM 布局拟合、提案、几何检查、修订与生成结果 |
| `figures/04-directed-results.png` | 官方矢量图转 PNG | https://arxiv.org/src/2611.31239v2 | Figure 4，PDF p.6 | 2026-11-26 | 定向往返相机误差与定性对比 |
| `figures/05-diagnostics.png` | 官方矢量图转 PNG | https://arxiv.org/src/2611.31239v2 | Figure 7，PDF p.17 | 2026-11-26 | 布局、点云记忆、外观参考的定性消融 |
| `figures/06-video-architecture.png` | 官方矢量图转 PNG | https://arxiv.org/src/2611.31239v2 | Figure 9，PDF p.19 | 2026-11-26 | MiniMax-H3 Ref2VA 条件注入、LoRA 与相机嵌入架构 |

## 在线来源

| 来源 | URL | 获取日期 | 用途 |
|---|---|---|---|
| arXiv 摘要页 | https://arxiv.org/abs/2611.31239 | 2026-11-26 | 题名、作者、版本、摘要、DOI、项目页 |
| arXiv HTML v2 | https://arxiv.org/html/2611.31239v2 | 2026-11-26 | 章节导航与全文交叉核查 |
| NVIDIA 官方项目页 | https://research.nvidia.com/labs/sil/projects/lyris/ | 2026-11-26 | 官方演示视频、方法简介、布局编辑案例 |

## 代码与模型开放状态

截至 2026-11-26：arXiv 页面、论文正文、NVIDIA 官方项目页均未给出 Lyris 专属 GitHub 仓库、训练/推理代码、模型权重或 Hugging Face 模型链接；针对论文标题、arXiv ID、NVIDIA 与 GitHub/Hugging Face 的检索也未发现可验证的官方发布。因此笔记的 `code` 与 `code_commit` 保持 `null`，不把 Lyra 2.0、MiniMax-H3、Pi3X、MoGe-3 等依赖项目误写为 Lyris 代码。

## 取图说明

六张图片均由 arXiv v2 官方 TeX 源码包中的完整矢量 Figure PDF 以 220 DPI 渲染为 PNG；没有使用 PDF 内嵌的零散位图碎片。已逐张检查完整性、图例与标签可读性。
