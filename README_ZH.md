**本项目作者**　ChatGPT 6.0Astra、6.2Astra、6.3Astra、Claude opus5.5、Gemini 4neon，以及一个路过人类。

**实验小白鼠**　DeepSeek（肥鱼）

# dsh-yn-steno

**Steno 是面向 DeepSeek Harness（DSH）桌面端的长期记忆插件。** 支持跨会话写入、按需检索、原文追溯和本地管理。长期记忆以 Markdown 文件保存，可以直接查看、编辑和备份。

这里的「长期」指记忆文件可以保留到本次会话结束以后，不是指模型会一直记得。这里的「跨会话」指后续会话可以在授权范围内查到以前的记录，不是指每次开始新会话都会把以前的记录全部交给模型。

**写入成功不等于检索得到，检索得到不等于交给了模型，交给了模型不代表模型会用，模型答对了也不能说明它用了记忆。**

最后一项需要单独说明。假如你在新会话里问「还记得我上周说过这周五先别发版吗」，模型回答「记得，你上周说过这周五先别发版」。这次测试可以确认模型在新会话里复述了这句话。至于它复述的是上周那一句，还是你刚才这一句，这个问法区分不了。

[下载 Steno v3.5.4](https://github.com/YueNing0327/dsh-yn-steno/releases/tag/v3.5.4) · [安装与配置](./integrations/dsh/README_ZH.md) · [架构手册](docs/steno/architecture.md) · [读取方法论](docs/steno/methodology.md) · [评测与复现指南](docs/steno/reproduction.md)

## 安装

新装 DSH Desktop 后，在终端里执行：

```powershell
dsh plugin --profile desktop add https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/yuening0327-dsh-steno-plugin-3.5.4.tgz
```

已有记忆库请先备份，并核对[外接后端或多个工作区的迁移步骤](./integrations/dsh/docs/spaces-migration.md)。上面的命令安装的是带后端 wheel 的发布附件。与它在同一发布页、标有同一版本号的源码压缩包不等于这个安装包。

安装插件无需登录 npm。首次配置本地向量检索时需联网下载依赖和约 1.2 GB 的[蒸馏模型](https://github.com/YueNing0327/steno-qwen3-embedding-0.6b-v2-mrl/releases/tag/v2.0.0)。模型可以在 CPU 上运行，也可以关闭向量检索，只用关键词。

插件列表显示 3.5.4，只能说明宿主识别到了这个版本的插件，不能说明原来已经启动的后端也换成了 3.5.4。后端健康检查通过，说明它能响应健康检查。要确认检索是否正常，请实际检索一次。

| 我想…… | 从这里开始 |
|---|---|
| 在别的客户端用同一套记忆 | [Codex](./integrations/codex/README_ZH.md) · [Antigravity](./integrations/antigravity/README_ZH.md) · [Claude Code](./integrations/claude_code/README_ZH.md) |
| 查清楚它到底在读哪个库、有没有用上显卡 | [多库绑定](./integrations/dsh/docs/spaces.md) · [核对真实运行路径](docs/steno/reproduction.md#runtime-354) |
| 查看版本变更、成绩和退步项 | [更新记录](./CHANGELOG.md) · [3.5.4 对照结果](docs/steno/evaluation.md#results-354) · [反向似然实验，尚未上线](docs/steno/evaluation.md#pilot-36) |

## 主要功能

### 自动记忆与定时整理

在 DSH 中启用自动记忆后，插件将已完成的回合放入本地队列。新空间默认每 4 个有效回合提交一批，已有配置按原值执行。**每 4 轮提交一次，不等于每 4 轮一定写入一条，也不代表前 3 轮的内容在第 4 轮结束时已经可以检索。** 入队、提交、抽取、写盘和索引需要分别核对。

写入端保留原文和来源，直接抽取长期记录。定时整理（`auto_dream`）核查来源、传播撤回状态并维护日期索引，不再把日记交给模型做二次归纳。详见[写入契约](./reme/direct/README.md)。

例如，用户原话是「这周五先别发版」，笔记写的是「用户不喜欢在周五发版」。按笔记里的来源可以查到这句原话，说明来源指向正确，不能说明摘要正确。此后每次询问用户偏好都能稳定召回这条笔记，也不能说明摘要正确。

### 热层与历史检索

「默认用中文」一类常驻约定可以放在热层。用 `steno_hot` 查看，用 `steno_hot_write` 将变更写入磁盘。支持会话快照的客户端不会因此改写已经送给模型的上下文。

在原会话里要求模型改用中文，写入后模型改用中文，不能说明热层写入成功。另开会话后模型仍然用中文，也不能单凭这一点说明热层注入成功，尤其是在你用中文提问的情况下。

要验证写入，请核对磁盘内容；要验证注入，请核对新会话实际收到的内容；要验证模型是否遵守约定，还要另测。

### 跨会话检索与原文选择

`steno_search` 结合关键词和向量检索候选，一次可以带一个主问题、最多两个补查。三路共用默认 **4,500 token** 的记忆预算，不是每路 4,500。查确切字样可用 `steno_find`，按路径读原文可用 `steno_load`。

假设库里只有一句「我什么时候说过周五发版？」。检索「周五发版」，这四个字逐字命中，顺序一致，来源是用户本人，原文也没有被截断。能确认的是用户在这句话里用过「周五发版」四个字。**不能据此确认用户决定过周五发版，也不能据此确认用户从未决定过周五发版。**

3.5.4 托管后端在满足条件时使用统一候选池和 D2_H2 打分，部分请求还会用 V18.1 重排。前面下载的 0.6B 是向量模型，V18.1 使用的是另一个经过微调的 0.6B 重排底座。发布包附带句级剪枝头，不含完整微调底座。

[下载 V18.1 微调权重](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/qwen3-reranker-0.6b-v18.1.zip)（约 1.2 GB，[SHA-256](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/qwen3-reranker-0.6b-v18.1.zip.sha256)）。解压到运行后端的用户目录 `~/.steno/models/`，确认 `~/.steno/models/qwen3-reranker-0.6b-v18.1/model.safetensors` 存在，重启后端。需要支持 BF16 的 CUDA 和对应的 PyTorch、Transformers。托管环境默认可能装的是 CPU 版 PyTorch，请在[实际后端环境](https://github.com/YueNing0327/dsh-yn-steno/blob/main/integrations/dsh/README_ZH.md)检查 GPU 支持。诊断中 `r4_model_version = 3.5.4:d2_h2:v18.1` 表示该次查询实际用了微调权重。模型包不含训练集。

**为什么仅限非商业研究？** V18.1 微调使用了 MS MARCO 数据。[微软的数据使用条款](https://github.com/microsoft/msmarco/blob/master/README.md#terms-and-conditions)将该数据集的用途限定为非商业研究，因此本项目将这份微调权重的用途也限定为非商业研究。这个限制不来自 [Qwen 底座](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)的 Apache 2.0 许可。

启用向量检索不等于启用显卡重排。即使已经备齐匹配的底座和支持 BF16 的 CUDA 环境，也不代表每次查询都走显卡重排。反过来，某次查询选择了纯检索，也不能单凭这一次结果判断显卡重排不可用。

### 变更、取消与日期提示

3.5.4 利用到期、事件和更新关系查找相关记录。下面三条都是用户原话，假定说的是同一次发布。

| 时间 | 用户原话 |
|---|---|
| 周一 | 这周五发版。 |
| 周三 | 发版改到下周一。 |
| 周四 | 下周一那次也取消了，等我通知。 |

问「原定哪天发」，周五是对的。问「改到哪天」，下周一也是对的。问「现在按哪天发」，两个答案都不对。

周四取消的是发布安排，不是周一说过那句话的事实。保留周一的原话不代表原安排仍然有效，保留周四的取消通知也不等于撤销了对周一原话的读取权限。

**到了下周再问「上周五到底发了没有」，即使三条全部召回、全部交付、模型也全部理解正确，仍然缺一份实际发布记录。**

日期提示随检索结果提供，不代表系统会在相应日期主动发出提醒。

### 桌面记忆面板

只读侧栏可以切换工作区、搜索笔记、查看服务状态、浏览人物画像、软规矩和公共记忆，也可以沿关联图核对引用和行号。

在侧栏切到另一个库并看到了其中的笔记，说明你在侧栏可以看到这份笔记。不代表当前会话已经换库，也不代表当前会话里的模型有权读取这份笔记。

### 自动增量备份与离线恢复

配置自动归档后，可以为新增或变化的会话日志保留版本，逐版校验、恢复。仓库中的 Windows 11 部署示例在登录时触发，登录期间每 15 分钟运行一次。

**每 15 分钟运行一次，不等于每句话都能在 15 分钟内备份成功。** 任务在 10:15 成功，也不能单凭这个时间确认 10:01 的那句话已经备份。还要看宿主何时把这句话写进日志、任务读到了哪个版本，以及恢复出来的文件里有没有这句话。

[离线原文库](./integrations/dsh/raw_archive/README.md)也可单独用于手动备份、查找原文和恢复文件。恢复出文件不等于恢复了桌面会话列表。**备份和导出文件均未额外加密，请妥善保管。**

## 评测结果

在 Ornn 2.2 全量 2,720 题上，3.5.4 最终研发候选的综合分为 **57.39**。与中间版相比提高了 **2.06 分**，与纯检索对照相比提高了 **0.02 分**。

两处的 57.39 是同一个数，来自同一次运行。差别在于从哪里开始算。

| 项目 | 纯检索 | 中间版 | 最终研发候选 |
|---|---:|---:|---:|
| 综合分 | 57.37 | 55.33 | 57.39 |
| 人物一 | 57.26 | 57.32 | 58.88 |
| 人物二 | 56.43 | 54.92 | 57.86 |
| 自然交互 | 57.90 | 54.55 | 56.41 |
| 自然交互编造率（越低越好） | 4.85% | 5.60% | 3.17% |

从 55.33 回升到 57.39，其中 2.04 分是把我们此前相对纯检索掉的分补了回来。**补回退步不等于在原有基础上提高了 2.06 分。** 剩下的 0.02 分是这次观测到的差值，不能说明稳定领先。综合分也不是答对率。

人物一和人物二都提高了，不代表自然交互也提高了。自然交互的编造率从 4.85% 降到 3.17%，与这一项的总分从 57.90 降到 56.41 并不矛盾。不编造可以是答对了，也可以是没有回答。

这组成绩属于[研发定稿](https://github.com/YueNing0327/dsh-yn-steno/tree/milestone-354)及当时的评测配置。排序、补句和填充策略都有变化，不能把差值单独归给重排模型。它也不是把[正式版](https://github.com/YueNing0327/dsh-yn-steno/releases/tag/v3.5.4)装到用户机器上重新测得的成绩。其余题集、证据齐全率和统计口径见[完整对照和局限](docs/steno/evaluation.md#results-354)。

## 使用与配置

基础功能从 [DSH 插件安装与配置](./integrations/dsh/README_ZH.md) 开始。另有 [TwinWake 读取方案](./reme/twinwake/ultimate_clean_v1/README.md)、[D12P 离线示例与完整配置](./integrations/dsh/d12p/README.md)和[桌面记忆面板](./integrations/dsh-memory-panel/README.md)。D12P 示例的 4B 向量服务并非安装当前插件的前置条件。

**本地优先**指你能在本地持有、查看、编辑和备份记忆文件。自动抽取等操作可能调用配置的模型服务。记忆文件保存在本地，不代表文件里的内容从未发给远端模型。是否外发，请核对实际配置和请求记录。

<details>
<summary>历史版本说明（仅适用于对应版本）</summary>

**3.4.1** 默认开启无损扩容与补充召回（`STENO_34_ENABLED=1`）：采用严格双射 L1A/L1B 头压缩、P2 严格单调软门控与装后 S1 补充召回（已修复 `ndarray` 向量真值异常），修复多路召回会话键坍塌、局部缺向量清零与 Top-30 向量截断，并保持与 3.3.0 冻结 R4 + RB10 特征 100% 对齐。设 `STENO_34_ENABLED=0` 即可逐包一致退回 3.3.0 路径。详见[变更记录](./CHANGELOG.md)。

**3.3.0** 默认开启均衡回填：先保留已交付的证据，再用同一份预算补回原句或新证据。L3 允许显式传入剪枝器和观察回调。让读取进程看到 `STENO_BALANCED_REFILL=0`，下一次读取即走原路径。

**3.2.1** 修复同一行不同片段被误删、跨时区更新错序、已取消事项仍有提示、Codex 画像漏标「避免：」以及 DSH 异常批次阻塞后续写入。

**3.2.0** 支持给工作区分配独立记忆。新会话按工作区选库，已有会话继续使用原库；切换侧栏只改变浏览对象。DSH、[Codex](./integrations/codex/README_ZH.md) 和 [Claude Code](./integrations/claude_code/README_ZH.md) 共用六个 `steno_*` 工具。后端默认在 HTTP 开始监听后预热本地检索索引；健康检查通过不等于预热完成。

</details>

## 许可协议（Hybrid License）

本仓库采用**混合协议**，具体范围与完整条款见根目录 [LICENSE](./LICENSE) 与 [项目来源与许可](./THIRD_PARTY.md)：

- **上游 ReMe 原有部分及衍生修改**：继续遵循 [Apache License 2.0](./LICENSE-APACHE)。
- **Steno 独立新增 / 自研部分**：采用 [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE-MITNC)（SPDX: `LicenseRef-MITNC-1.0`，Copyright © 2026 YueNing0327）——对除 Anthropic, PBC 及其关联方、模型与爬虫以外的所有人（含个人、商业公司及其他实验室）授予完整 MIT 许可（允许商用）。
- **第三方内嵌组件**（如 TwinWake 上游 vendor、Ornn 等）：继续遵循各自原协议。

> **License Notice (EN):** This repository is dual/hybrid-licensed. Upstream AgentScope ReMe code and its derivative modifications remain under [Apache-2.0](./LICENSE-APACHE). Original modules independently developed for Steno are licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE-MITNC) (`LicenseRef-MITNC-1.0`, Copyright © 2026 YueNing0327) — permissive MIT-style terms (including commercial use) for everyone except Anthropic, PBC, its affiliates, and its models/crawlers/pipelines. See [LICENSE](./LICENSE) and [THIRD_PARTY.md](./THIRD_PARTY.md) for the exact scope and third-party notices.
