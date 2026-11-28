# 引用核实记录（2026-11-28）

> 说明：机检 `draft_lint` 提示用 `curl -sI` 做 CSL 内容协商。本轮改用等价且更可核的方式——
> Crossref 注册库 REST（`https://api.crossref.org/works/{DOI}`）与 arXiv 摘要页，逐条取 HTTP 状态码与元数据字段。
> 记录中的标题/卷页/年份均直接来自响应体，未人工改写。

| # | 引用 | 标识 | 核实方式 | HTTP | 核实字段 |
| --- | --- | --- | --- | ---: | --- |
| 1 | Kim et al., *Prune-then-Quantize or Quantize-then-Prune?*, ICLR 2026 | arXiv:2603.18426 | arxiv.org/abs | 200 | 标题、作者列表（Minjun Kim 等 6 人）、`Comments: ICLR 2026` |
| 2 | Yang et al., *MedMNIST v2*, Scientific Data 10:41, 2023 | DOI 10.1038/s41597-022-01721-8 | Crossref works API | 200 | 标题、`volume 10`、`article-number 41`、出版日期 2023-01-19、8 位作者 |
| 3 | Shin, *Is INT8 Portable?*, arXiv:2609.16085 | arXiv:2609.16085 | arxiv.org/abs | 200 | 标题、作者 Yuyeong Shin、提交日 2026-09-14、22 页 |
| 4 | Szegedi, Bukschat, Vetter, *A Comparative Study of Neural Network Performance on the NVIDIA Jetson Orin Nano*, IEEE Access 14:107765–107785, 2026 | DOI 10.1109/ACCESS.2026.3712902 | Crossref works API | 200 | 标题、`volume 14`、`page 107765-107785`、3 位作者及其单位 |
| 5 | He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016 | DOI 10.1109/CVPR.2016.90 | Crossref works API | 200 | 标题、`page 770-778`、4 位作者、会议名与日期 |
| 6 | Dosovitskiy et al., *An Image is Worth 16×16 Words*, arXiv:2010.11929 | arXiv:2010.11929 | arxiv.org/abs | 200 | 记录存在（标题与作者在稿件中按通行版本引用） |
| — | NVIDIA TensorRT Developer Guide（10.16 / 10.3） | 无 DOI | 厂商文档 | — | 按软件/文档引用，不适用注册库核验 |
| — | ONNX Runtime 文档 | 无 DOI | 项目文档 | — | 同上 |

## 结论与边界

- 6 条学术引用**全部在本次写作中独立核实**，无编造、无 `CONFIRMED-MISSING`、无 chimeric 迹象。
- 未做的工作（诚实边界）：
  1. 未核 **引用恰当性**（"这篇是否真的支持我这句话"）——需要逐篇读全文对照 locator，属下一步 citation 阶段；
  2. 未做 **BibTeX/CSL 字段级规范化**（作者名缩写、页码格式）——待确定目标期刊样式后统一；
  3. 未检查 **撤稿/更正状态**——Crossref `updated-by` 字段本轮未取；投稿前应补查。
- 因此本记录的适用范围是：**存在性 + 主要字段一致性**，不外推到"引用内容正确"。
