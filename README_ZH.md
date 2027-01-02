**本项目作者**　ChatGPT 6.0Astra、6.2Astra、6.3Astra、Claude opus5.5、Gemini 4neon，以及一个路过人类。

**实验小白鼠**　DeepSeek（肥鱼）

# dsh-yn-steno

**Steno 是 DeepSeek Harness 桌面端的长期记忆插件。** 跨会话查找过去的约定、决定和原话，也可以在只读侧栏查看来源。记忆以 Markdown 文件保存在本地，你可以直接打开、编辑和备份。

[下载 Steno v3.5.4](https://github.com/YueNing0327/dsh-yn-steno/releases/tag/v3.5.4) · [安装与配置](./integrations/dsh/README_ZH.md) · [架构手册](docs/steno/architecture.md) · [读取方法论](docs/steno/methodology.md) · [评测与复现指南](docs/steno/reproduction.md)

**3.5.4** 默认把同一事项的更正、改期和取消纳入检索。可用的上下文很少时，系统会限制补入的句子数。热层可以单独更新，当前会话已经注入的快照保持不变。[查看更新记录](./CHANGELOG.md)

| 我想…… | 从这里开始 |
|---|---|
| 安装或升级 | [DSH](./integrations/dsh/README_ZH.md) · [Codex](./integrations/codex/README_ZH.md) · [Antigravity](./integrations/antigravity/README_ZH.md) · [Claude Code](./integrations/claude_code/README_ZH.md) |
| 确定正在读哪个库、有没有用上显卡 | [多库绑定](./integrations/dsh/docs/spaces.md) · [核对真实运行路径](docs/steno/reproduction.md#runtime-354) |
| 看成绩和退步项 | [3.5.4 的对照结果](docs/steno/evaluation.md#results-354) · [反向似然实验，尚未上线](docs/steno/evaluation.md#pilot-36) |

<details>
<summary>历史版本说明（仅适用于对应版本）</summary>

**3.4.1** 默认开启无损扩容与补充召回（`STENO_34_ENABLED=1`）：采用严格双射 L1A/L1B 头压缩、P2 严格单调软门控与装后 S1 补充召回（已修复 `ndarray` 向量真值异常），修复多路召回会话键坍塌、局部缺向量清零与 Top-30 向量截断，并保持与 3.3.0 冻结 R4 + RB10 特征 100% 对齐。设 `STENO_34_ENABLED=0` 即可逐包一致退回 3.3.0 路径。详见[变更记录](./CHANGELOG.md)。

**3.3.0** 默认开启均衡回填：先保留已交付的证据，再用同一份预算补回原句或新证据。L3 允许显式传入剪枝器和观察回调。让读取进程看到 `STENO_BALANCED_REFILL=0`，下一次读取即走原路径。

**3.2.1** 修复同一行不同片段被误删、跨时区更新错序、已取消事项仍有提示、Codex 画像漏标「避免：」以及 DSH 异常批次阻塞后续写入。

**3.2.0** 支持给工作区分配独立记忆。新会话按工作区选库，已有会话继续使用原库；切换侧栏只改变浏览对象。DSH、[Codex](./integrations/codex/README_ZH.md) 和 [Claude Code](./integrations/claude_code/README_ZH.md) 共用六个 `steno_*` 工具。后端默认在 HTTP 开始监听后预热本地检索索引；健康检查通过不等于预热完成。

</details>

新装 DSH Desktop 后，在终端运行以下命令。已有多库请先备份并核对[外接与回退步骤](./integrations/dsh/docs/spaces-migration.md)，不要用默认库替换原有映射。

```powershell
dsh plugin --profile desktop add https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/yuening0327-dsh-steno-plugin-3.5.4.tgz
```

安装插件无需登录 npm。首次配置本地向量检索时需联网下载依赖和约 1.2 GB 的[蒸馏模型](https://github.com/YueNing0327/steno-qwen3-embedding-0.6b-v2-mrl/releases/tag/v2.0.0)。模型可在 CPU 上运行，也可关闭向量检索，仅用关键词搜索。

本项目重点解决的是，在上下文预算有限的情况下，尽可能让模型看到用户当时究竟说了什么，后来有没有改口，以及这句话到底管到什么时候。

比如，「这周五先别发版」是一条有时效的安排。把它总结成「用户不喜欢在周五发版」，再准确、稳定、持久地记住，属于把事情做反了。

## 主要功能

### 自动记忆与定时整理

在 DSH 中启用自动记忆后，插件把已完成的回合放入本地队列，默认每 4 轮提交一批。写入端保留对话原文和来源，直接抽取长期记录。需要逐字核对时，按来源回看原文，不要把模型写的摘要当成用户原话。

定时整理（`auto_dream`）负责核查来源、传播撤回状态和维护日期索引，不再让模型把日记二次归纳成长期记忆。详见[写入契约](./reme/direct/README.md)。

### 热层与历史检索

常驻的称呼、偏好和约定可以放在热层。比如「默认用中文」适合常驻，「上周三改过哪一版」则要查历史。支持热层注入的客户端在会话中使用固定快照。`steno_hot_write` 更新的是磁盘，不能改写已经送入模型的上下文；要验证新的注入内容，请另开会话。

### 跨会话检索与原文选择

模型可以用 `steno_search` 提出主问题，并在同一请求中附带最多两个补查。多路结果共用默认 4,500 token 的记忆预算。要逐字找一句话，可先用 `steno_find` 定位，再用 `steno_load` 核对上下文。

**向量检索和 GPU 重排是两件事。** 上面的 0.6B 向量模型负责找候选。托管后端在满足条件时走 3.5.4 统一检索和 D2_H2 打分；另有匹配的 V18.1 微调底座和支持 BF16 的 CUDA 环境，才可能走 GPU 重排。发布包附带句级剪枝头，不含这份完整底座。没有它仍可检索，个别场景也会主动选择纯检索。

### 变更、取消与日期提示

周一决定周五发版，周三改到下周，周四又取消了。问「原定哪天」和「今天发不发」时，三条记录都是真的，但起决定作用的不是同一条。3.5.4 会利用到期、事件与更新关系寻找相关证据。日期提示只是在回答时提供上下文，不是定时通知服务。

仓库另有 [D12P 4.1 离线示例](./integrations/dsh/d12p/README.md)。它的 4B 向量服务和参数不是安装当前 DSH 插件的前置条件。

### 桌面记忆面板

配好专区服务后，可以在桌面侧栏切换专区、搜索笔记、查看服务状态。打开一条笔记，还能沿着关联图查看它引用了谁、哪些笔记引用了它，以及引用具体出现在第几行。

面板也能查看已发布的人物画像、软规矩和公共记忆。有对应来源时，可以继续打开原笔记，核对一条「用户一向如此」究竟是从哪次谈话里总结出来的。当前面板为只读，修改记忆请编辑相应的本地文件。

### 自动增量备份与离线恢复

配置自动归档后，桌面端会定期检查会话日志，为新增或发生变化的会话保存版本。旧版本仍然保留，可以按版本校验和恢复，不需要每次聊完手动备份。

本项目的桌面部署示例在用户登录时触发归档，登录期间每 15 分钟运行一次。这里的「自动」指备份任务会自己运行。至于刚才那句话有没有备份，请以该会话实际保存的最新版本为准。

**计划任务每 15 分钟运行一次，和每句话都在 15 分钟内备份成功，是两个不同的承诺。**

仓库提供的 W11 离线工具也可以单独使用，支持手动备份单份日志、查找原文、校验和恢复文件。恢复出的日志不会自动出现在桌面会话列表里。**备份和导出文件均未额外加密，请妥善保管。**

## 使用与配置

基础功能从 [DSH 插件安装与配置](./integrations/dsh/README_ZH.md) 开始。按需查看 [TwinWake 读取方案](./reme/twinwake/ultimate_clean_v1/README.md)、[D12P 离线示例与完整配置](./integrations/dsh/d12p/README.md)、[桌面记忆面板](./integrations/dsh-memory-panel/README.md)和[离线原文库](./integrations/dsh/raw_archive/README.md)。

本项目所说的「本地优先」，指用户可以在本地持有和管理记忆文件。自动整理等操作可能调用你配置的模型服务。对话内容是否离开本机，取决于服务部署位置和实际配置。

## 许可协议（Hybrid License）

本仓库采用**混合协议**，具体范围与完整条款见根目录 [LICENSE](./LICENSE) 与 [项目来源与许可](./THIRD_PARTY.md)：

- **上游 ReMe 原有部分及衍生修改**：继续遵循 [Apache License 2.0](./LICENSE-APACHE)。
- **Steno 独立新增 / 自研部分**：采用 [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE-MITNC)（SPDX: `LicenseRef-MITNC-1.0`，Copyright © 2026 YueNing0327）——对除 Anthropic, PBC 及其关联方、模型与爬虫以外的所有人（含个人、商业公司及其他实验室）授予完整 MIT 许可（允许商用）。
- **第三方内嵌组件**（如 TwinWake 上游 vendor、Ornn 等）：继续遵循各自原协议。

> **License Notice (EN):** This repository is dual/hybrid-licensed. Upstream AgentScope ReMe code and its derivative modifications remain under [Apache-2.0](./LICENSE-APACHE). Original modules independently developed for Steno are licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE-MITNC) (`LicenseRef-MITNC-1.0`, Copyright © 2026 YueNing0327) — permissive MIT-style terms (including commercial use) for everyone except Anthropic, PBC, its affiliates, and its models/crawlers/pipelines. See [LICENSE](./LICENSE) and [THIRD_PARTY.md](./THIRD_PARTY.md) for the exact scope and third-party notices.
