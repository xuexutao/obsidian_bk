# Sources

| 本地文件 | 材料类型 | 原始来源 | 论文位置 | 获取日期 | 用途 |
|---|---|---|---|---|---|
| `sources/paper.pdf` | 官方论文 PDF | https://arxiv.org/pdf/2611.12716v1 | 全文，10 页 | 2026-11-12 | 精读主来源 |
| `sources/arxiv-source.tar.gz` | arXiv 官方 LaTeX 源文件包 | https://arxiv.org/e-print/2611.12716 | 全文源码与论文原图 | 2026-11-12 | 复核公式、图注和实验数值 |
| `figures/01-teaser.png` | 官方论文原图 | https://arxiv.org/e-print/2611.12716 | Figure 1，p.1 | 2026-11-12 | 任务动机与表示总览 |
| `figures/02-primitive-family.png` | 官方论文原图 | https://arxiv.org/e-print/2611.12716 | Figure 2，p.2 | 2026-11-12 | Dirac 支撑与卷积核两轴设计空间 |
| `figures/03-method-pipeline.png` | 官方论文原图 | https://arxiv.org/e-print/2611.12716 | Figure 4，p.4 | 2026-11-12 | 总体渲染与优化流程 |
| `figures/04-convergence.png` | 官方论文原图 | https://arxiv.org/e-print/2611.12716 | Figure 5，p.5 | 2026-11-12 | 折线逼近曲线及 joint 视觉收敛 |
| `figures/05-densification.png` | 官方论文原图 | https://arxiv.org/e-print/2611.12716 | Figure 6，p.6 | 2026-11-12 | split、clone、relocation 与 merge |
| `figures/06-general-scenes-results.jpg` | 官方论文原图 | https://arxiv.org/e-print/2611.12716 | Figure 7，p.7 | 2026-11-12 | 一般场景定性比较 |
| `figures/07-hair-results.jpg` | 官方论文原图 | https://arxiv.org/e-print/2611.12716 | Figure 8，p.7 | 2026-11-12 | 头发 strand 几何比较 |

## 补充材料与项目页

论文正文多次引用 supplementary material 和 project webpage，但 arXiv v1 的摘要页、PDF、HTML 与官方源文件包均未给出独立补充材料或项目页 URL；截至 2026-11-12 未能从官方来源获取。正文因此没有披露的屏幕空间完整推导、Beta 核实现、attraction loss 细节、逐发型结果与视频比较，本笔记均明确标为“未披露/待补充材料核验”。

## 代码开源状态

截至 2026-11-12：论文写明“commit to fully release code”，但论文首页、arXiv 页面、正文、官方源文件以及以论文全名/短名和作者检索的公开结果均未出现官方仓库 URL。判定为**官方代码尚未开源（仅承诺后续发布）**，因此本次不写代码级实现章节，也不填写 `code_commit`。

## 一手材料复核记录

- 公式与方法：`sec/3_method.tex`、`sec/2_related_work.tex`、`sec/5_conclusions.tex`。
- 数据、训练协议与评测：`sec/4_experiments.tex`。
- 定量比较：`fig/benchmarks/benchmarks.tex`、`fig/geomhair/geomhair.tex`。
- 消融：`tab/ablation_components.tex`。
- 七张图片均来自 arXiv 官方源文件包，已逐张检查，图像完整、清晰，无 PDF 内嵌碎片拼接问题。
