# Steno 项目来源与许可

Steno（`dsh-yn-steno`）基于 [AgentScope 的 ReMe](https://github.com/agentscope-ai/ReMe) 开发，面向 DeepSeek Harness 桌面端扩展了记忆检索、原文追溯、记忆面板和离线归档等功能。

本仓库采用 **混合协议（Hybrid License）**，详见根目录 [LICENSE](./LICENSE)：

## 1. 上游 ReMe 原有部分 — Apache License 2.0

- 所有源自上游 [agentscope-ai/ReMe](https://github.com/agentscope-ai/ReMe) 的原始代码及其衍生修改，继续遵循 [Apache License 2.0](./LICENSE-APACHE)（Copyright 2025 Alibaba Group）。
- 上游项目介绍及使用说明：[中文](https://github.com/agentscope-ai/ReMe/blob/main/README_ZH.md) · [English](https://github.com/agentscope-ai/ReMe/blob/main/README.md)。这些说明针对上游版本，配置和功能可能与 Steno 不同。

## 2. Steno 自研新增部分 — MIT + NO CLAUDE License (MITNC-1.0)

- 本项目独立新增的自研模块、工具、权重、测试与文档（版权归属 `Copyright (c) 2026 YueNing0327`）采用 [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE-MITNC)（SPDX: `LicenseRef-MITNC-1.0`）。
- 协议要点：对**除 Anthropic, PBC（及其关联方、受其指派的人员、旗下模型/爬虫/训练与评测管线，如 Claude / Claude Code / ClaudeBot 等）以外的所有个人、学术机构与商业公司**授予完整 MIT 风格许可（允许使用、修改、分发与商用），同时明确保留针对 Anthropic 及其关联方的全部权利与文本数据挖掘（TDM）退出权。
- 适用范围包括（不含下述第三方原始依赖）：
  - `reme/twinwake/` 下的 Steno 自研检索与裁剪模块（含 `nextgen_v11/`、`rb_v10_distill_bala/`、`rb_v5_audit_clean/`、`ultimate_clean_v1/` 及 L4 打包与适配代码）
  - `integrations/dsh/d12p/` 下的自研 D12P 读取器代码及 [21 份推理参数](./integrations/dsh/d12p/d12p_vectors/external_weights.json)（含 t11 子目录中的自研参数）
  - `integrations/dsh-memory-panel/`（桌面记忆面板）
  - `integrations/dsh/raw_archive/`（W11 离线原文归档工具）
  - 独立新增的辅助模块、脚本与配套单元测试（详见 [LICENSE](./LICENSE) 清单）

## 3. 第三方组件许可

仓库中内嵌的第三方组件继续遵循各自原协议：

- **TwinWake 上游 vendor 代码**（`**/upstream/vendor/twinwake/**`）：沿用 [MIT 许可证](./reme/twinwake/LICENSE)（Copyright (c) 2026 TwinWake Contributors，另见 `integrations/dsh/d12p/licenses/TwinWake-MIT.txt`）。
- **Ornn 上游代码**（不含自研推理参数，`integrations/dsh/d12p/d12p_vectors/reader/t11/`）：沿用 [MIT 许可证](./integrations/dsh/d12p/d12p_vectors/reader/t11/Ornn-LICENSE.txt)（Copyright (c) 2026 Ornn8）。
- **lunar-python 日历数据与 tiktoken 正则片段**：沿用 MIT 许可证，详见 [integrations/dsh/d12p/d12p_full_date/NOTICE](./integrations/dsh/d12p/d12p_full_date/NOTICE)。
- 上游 ReMe 自带插件与子模块的原有许可证保持不变。

## Steno 3.5.4 可选重排模型 / Optional reranking model

V18.1 使用 [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) 的微调版本，并非直接加载原始底座。插件随附句级剪枝头，不含完整微调底座和训练语料。训练来源包括 [多语相关性数据集](https://huggingface.co/datasets/hotchpotch/qa-context-relevance-multilingual-140k) 的 MS MARCO 子集。

**为什么仅限非商业研究？** V18.1 微调使用了 MS MARCO 数据。[微软的数据使用条款](https://github.com/microsoft/msmarco/blob/master/README.md#terms-and-conditions)将该数据集的用途限定为非商业研究，因此本项目将这份微调权重的用途也限定为非商业研究。这个限制不来自 [Qwen 底座](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)的 Apache 2.0 许可。 这项说明仅针对单独下载的 V18.1 微调权重，不改变仓库代码的许可，也不授予第三方训练数据的使用权。

We fine-tuned V18.1 on data that included MS MARCO. Because [Microsoft’s terms](https://github.com/microsoft/msmarco/blob/master/README.md#terms-and-conditions) limit use of that dataset to non-commercial research, we distribute these fine-tuned weights for non-commercial research only. This is our distribution policy, not a requirement of the [Qwen base model’s Apache 2.0 license](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B). This does not change the repository’s code license or grant rights to the training data.
