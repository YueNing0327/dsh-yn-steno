**本项目作者**　ChatGPT 6.0Astra、6.2Astra、6.3Astra、Claude opus5.5、Gemini 4neon，以及一个路过人类。

**实验小白鼠**　DeepSeek（肥鱼）

# dsh-yn-steno

**Steno 是 DeepSeek Harness（DSH）桌面端的长期记忆插件。** 它把对话中值得留用的内容写成本地 Markdown 笔记，供以后的会话检索、回查原文。你也可以自己打开看。

举个例子。假定整个记忆库里只有下面这一句：

> 用户：我什么时候说过周五发版？

现在查「周五发版」。找到了。四个字，一个不少，顺序正确，出自用户本人，能定位到原文。把检索结果限制为一条，它还排第一。

**如果据此决定周五发版，建议把检索结果往左多读七个字。**

[下载 Steno v3.5.4](https://github.com/YueNing0327/dsh-yn-steno/releases/tag/v3.5.4) · [安装与配置](./integrations/dsh/README_ZH.md) · [架构手册](docs/steno/architecture.md) · [读取方法论](docs/steno/methodology.md) · [评测与复现指南](docs/steno/reproduction.md)

## 安装

新装 DSH Desktop 后，在终端里执行：

```powershell
dsh plugin --profile desktop add https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/yuening0327-dsh-steno-plugin-3.5.4.tgz
```

已有记忆库请先备份，尤其是[外接后端或多个工作区](./integrations/dsh/docs/spaces-migration.md)。上面装的是发布附件。GitHub 也提供一个叫「Source code」的压缩包，里面确实有源代码。要装带后端 wheel 的插件，请下载上面那个 `.tgz`。

安装插件无需登录 npm。首次配置本地向量检索时需联网下载依赖和约 1.2 GB 的[蒸馏模型](https://github.com/YueNing0327/steno-qwen3-embedding-0.6b-v2-mrl/releases/tag/v2.0.0)。模型可以用 CPU 跑，也可以关闭向量检索，只用关键词。

| 我想…… | 从这里开始 |
|---|---|
| 在别的客户端用同一套记忆 | [Codex](./integrations/codex/README_ZH.md) · [Antigravity](./integrations/antigravity/README_ZH.md) · [Claude Code](./integrations/claude_code/README_ZH.md) |
| 查清楚它到底在读哪个库、有没有用上显卡 | [多库绑定](./integrations/dsh/docs/spaces.md) · [核对真实运行路径](docs/steno/reproduction.md#runtime-354) |
| 看这版改了什么，哪些地方改差了 | [更新记录](./CHANGELOG.md) · [3.5.4 对照结果](docs/steno/evaluation.md#results-354) · [反向似然实验，尚未上线](docs/steno/evaluation.md#pilot-36) |

## 主要功能

### 自动记忆与定时整理

在 DSH 里启用自动记忆后，插件把已完成的回合放进本地队列。新空间默认每 4 个有效回合提交一批，已有配置按原值执行。写入端保留对话原文和来源，直接抽取长期记录。

例如，用户说「这周五先别发版」，整理成「用户不喜欢在周五发版」。这条偏好可以跨会话保存，可以做向量索引，可以增量备份，换一台机器也能恢复。

**它从写进去的那天起就是错的。**

所以我们保留来源。需要核对时，请看那一句话，尤其是「这」字。定时整理（`auto_dream`）会核查来源、传播撤回状态和维护日期索引，不再把日记交给模型二次归纳。能核对到出处，也不保证摘要忠实。[写入契约](./reme/direct/README.md)

### 热层与历史检索

「默认用中文」适合放在每次都要看的热层。「上周三到底改了哪一版」适合查历史。上一节那条偏好如果再放进热层，可以省去每次检索才出错的麻烦。

用 `steno_hot` 查看常驻内容，`steno_hot_write` 更新磁盘。支持会话快照的客户端不会因此重写已经送给模型的提示。验证新内容能否自动注入，请另开会话；不要刚写完就在原对话里问一句「我刚才让你记住什么」，然后宣布跨会话测试通过。

### 跨会话检索与原文选择

`steno_search` 结合关键词和向量找候选，一次可以带一个主问题、最多两个补查。三路共用默认 **4,500 token** 的记忆预算。确切字样用 `steno_find` 找，知道文件路径可用 `steno_load` 读。一次没查到，只说明这次没查到；若返回的是报错，连这句结论也请先收回。

**「为什么不用向量检索？」**

用了。假如周一说「周五发版」，周四说「算了」，现在问「周五发不发版」，周一那句话确实更像问题。再换一个更擅长判断两句话像不像的模型，完全有可能更加确信这一点。

3.5.4 的托管后端在满足条件时使用统一候选池和 D2_H2 打分，也可以让 V18.1 再排一次。上面下载的 0.6B 是向量模型。另一个 0.6B 是微调过的重排模型。**相同的是参数规模。** 发布包带句级剪枝头，不带完整微调底座。没有匹配的底座或支持 BF16 的 CUDA 环境，仍可走纯检索；条件齐备，有些场景也会主动选纯检索。

### 变更、取消与日期提示

刚才那个「算了」举得不严谨。周四你们也可能在讨论晚饭。为免给本项目多算一道答对的题，下面重举。

| 时间 | 用户原话 |
|---|---|
| 周一 | 这周五发版。 |
| 周三 | 发版改到下周一。 |
| 周四 | 下周一那次也取消了，等我通知。 |

- 问「原定哪天发」，周一的记录能回答。
- 问「现在按哪天发」，目前没有定下新的日期。
- 问「上周五到底发了没有」，到了下周再把这三条读一遍，仍然缺实际发布记录。

3.5.4 会利用到期、事件和更新关系寻找相关证据。取消通知本身值得保留，否则下次又只剩原计划。日期提示随证据交给模型，不负责到点催你发版。**也不负责发版。**

### 桌面记忆面板

侧栏可以切换工作区、搜索笔记、查看服务状态、浏览人物画像、软规矩和公共记忆。沿关联图可查笔记之间的引用和行号。有来源时，可以核对「用户一向如此」是哪一次如此。

当前面板只读。切换侧栏改变的是你在看哪个库，不改变已有会话绑定，更不能据此给另一个工作区开通读取权限。

### 自动增量备份与离线恢复

配置自动归档后，可以为新增或变化的会话日志保留版本，逐版校验、恢复。仓库里的 Windows 11 部署示例在登录时触发，登录期间每 15 分钟运行一次。

**上次任务成功是 10:00，用户说话是 10:01。** 如果这时候问刚才那句话有没有备份，拿 10:00 的成功日志来证明，时间上略有困难。请查该会话实际归档的最新内容。

[离线原文库](./integrations/dsh/raw_archive/README.md)也可以单独手动备份、查原文和恢复文件。恢复出的日志不会自动出现在桌面会话列表里。**备份和导出文件均未额外加密，请妥善保管。**

## 评测结果

**「那你们折腾了半天，重排到底提高了多少？」**

在 Ornn 2.2 全量 2,720 题上，纯检索对照的综合分为 **57.37**，3.5.4 最终研发候选为 **57.39**。

**提高了 0.02 分。小数点没有打错。**

如果从我们中途改到 55.33 的那一版开始算，就提高了 2.06 分。中途那一版也是我们改的。这大概可以解释为什么有必要保留一份没改过的对照。

| 同一次比较 | 纯检索 | 中间版 | 最终研发候选 |
|---|---:|---:|---:|
| 人物一 | 57.26 | 57.32 | 58.88 |
| 人物二 | 56.43 | 54.92 | 57.86 |
| 自然交互 | 57.90 | 54.55 | 56.41 |
| 自然交互编造率（越低越好） | 4.85% | 5.60% | 3.17% |

如果只报人物一和人物二，看起来进步很大。如果只报自然交互，看起来应该回滚。如果只报编造率，我们又可以把刚才的回滚撤销。

这次比较能支持的是：**综合分基本打平，各项有得有失。** 综合分不是答对率，0.02 分也不能证明稳定领先。候选同时改了排序、补句和填充策略，不能把差额全归给重排模型。

这里测的是[研发定稿](https://github.com/YueNing0327/dsh-yn-steno/tree/milestone-354)，不是装完[正式版](https://github.com/YueNing0327/dsh-yn-steno/releases/tag/v3.5.4)又考了一次。想核对另几套卷、看证据在哪一步丢的，或确认我们有没有挑成绩报，请看[完整对照和局限](docs/steno/evaluation.md#results-354)。

## 使用与配置

基础功能从 [DSH 插件安装与配置](./integrations/dsh/README_ZH.md) 开始。另有 [TwinWake 读取方案](./reme/twinwake/ultimate_clean_v1/README.md)、[D12P 离线示例与完整配置](./integrations/dsh/d12p/README.md)和[桌面记忆面板](./integrations/dsh-memory-panel/README.md)。D12P 示例的 4B 向量服务并非安装当前插件的前置条件。

**本地优先**指你能在本地持有、查看、编辑和备份记忆文件。自动抽取等操作可能调用配置的模型服务。文件放在本地，和文件里的话从未发给远端模型，是两件需要分别核实的事。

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
