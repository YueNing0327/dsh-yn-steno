# Steno v3 DeepSeek Harness 插件使用指南（`@yuening0327/dsh-steno-plugin`）

[English Guide](./README.md)

> **3.5.4 正式版**：[五字段写入契约](../../reme/direct/README.md)与新版状态、笔记页使用真实插件接口。切换浏览空间不会改变会话归属。需要重整时，在「状态」选择当前空间或全部空间，先预览再确认；全部空间按库执行，跳过原因逐库显示。仅所有者可显式选择其他受管库，回滚按可恢复快照逐库执行，不是跨库原子操作。

**Steno**（`@yuening0327/dsh-steno-plugin`，v3.5.4）是面向 **DeepSeek Harness（DSH）** 的独立、本地优先长期记忆套件，托管于 [YueNing0327/dsh-yn-steno](https://github.com/YueNing0327/dsh-yn-steno)，基于上游 [AgentScope ReMe](https://github.com/agentscope-ai/ReMe) 深度扩展。

建议从[安装与空间设置](#2-安装与空间设置)开始，使用含 Python wheel 的正式 `.tgz`。GitHub 自动生成的源码压缩包不是安装包。默认提供：

- **7 个统一 `steno_*` 工具**：`steno_search`、`steno_find`、`steno_list`、`steno_load`、`steno_write`（原子只新建）、`steno_hot`、`steno_hot_write`。
- **热层系统提示注入**（`order: 10300`、`interpolate: false`、`WeakMap` 会话快照、鉴权失败不注入）。
- **多空间记忆浏览器**（`remePanel/*` 浏览接口只读；状态页的重整、回滚是单独的管理操作）。
- **托管启动**：默认自动准备运行环境、端口和模型；旧版手工引导脚本并非新装的必经步骤。

### 3.5.4 读写与升级

托管后端默认开启 `STENO_35_GA_ENABLED=1`。D2_H2 重排权重随插件提供，0.6B 向量模型另行下载。缺少必要向量或依赖时，检索可能回退到 R4。自动记忆使用五字段直写；旧版写入和二次蒸馏流程已移除。升级前请先备份，外接服务需单独核对后端版本。

`STENO_354_ENABLED=1` 是托管后端的默认值，**不等于每次查询都用了 GPU**。新版会按场景选择纯检索或 V18.1 重排。后者最多重排 120 条候选，匹配句最多补 6 条，仍受整包预算约束。安装和验证见下文。

### 3.3.0 均衡回填

默认开启 `STENO_BALANCED_REFILL=1`。先固定原包已交付的证据，再用剩余预算和去掉助手标题重复时间省下的空间，补回原句或加入其他获准证据。每一步都按整包计数；授权变化优先处理。L3 支持显式传入 `pruner` 和 `observer`。

让**读取进程**看到 `STENO_BALANCED_REFILL=0`，可单独关闭均衡回填；它不撤销后续版本的其他改动。只在另一个终端设置变量不会改变已启动的后端。外接后端请单独升级，按发布页的 SHA-256 核对 `reme-ai 0.4.3` 构建。

### 3.2.1 修复

修复同一行不同片段被误删、跨时区更新错序、已取消事项仍有提示、Codex 画像漏标「避免：」以及 DSH 异常批次阻塞后续写入。

### 3.2.0 客户端变更

- 与 stdio 适配器共用一个 Node ESM 内核。涉及个人历史时，先按用户原始核心问题检索；建议或判断可能被过往事实推翻时再加 1–2 条中性补查，不预设限制存在。按路径、字面行号和正文逐步回查笔记。
- 主动记事传 `title` + `summary`，显式路径传 `path` + `name` + `description` + `content`。更正须新建，并以 `metadata.supersedes_ids` 关联旧记录。两种模式均检查凭证、实际目录、文件锁、SHA-256 去重和本地文件与 HTTP 读回的一致性。外接后端的 `dataDir` 必须对应实际的 `control/`、`memory/`，仅有远程地址时不可假设能写。
- 仍须先把匹配的托管 Python wheel 放入 `vendor/wheels/`，再运行 `npm run pack:check`。打包自动暂存共用内核运行文件，解包逐字节核对并在源码树以外试导入；不要禁用 npm 生命周期脚本。

### 3.2.0 后端预热

Steno v3 HTTP 开始监听后默认在后台准备本地索引，批量计算 BM25 所需统计量，不调用模型生成答案。健康检查可以先返回；预热未结束就查询，仍可能等待建索引。将后端环境变量 `STENO_STARTUP_WARMUP=0` 并重启可恢复按需构建。外接服务须另行更新后端；仅更换插件不会更新已有 Python 环境。

### 3.1.1 后端变更

- `steno_search` 首查时，默认从当前可见且有可靠日期的记忆里找最多三条到期或与问题中的日期冲突的记录，提升排名并带上时间线索。它不是后台闹钟，不主动发通知，也不保证每条候选都能进入最终回答。要恢复原检索行为，在后端进程中设置 `STENO_DUE_INDEX_ENABLED=0` 并重启。 带日期的日记（如 `daily/YYYY-MM-DD.md`）按本地日历处理，未来日期的日记不参与当下检索。无日期笔记仍可普通检索，不推定到期日。
- 缓存热查所需的索引和分词结果，合并重复计算；装箱按实际渲染长度核算，保留 4,500 token 硬上限和撤回检查。


---

## 1. 上游署名、许可协议与上游 ReMe 差异说明

### 上游署名与混合协议
- **上游基础**：源自 [agentscope-ai/ReMe](https://github.com/agentscope-ai/ReMe)（Copyright 2025 Alibaba Group），原有代码及其衍生修改继续遵循 [Apache License 2.0](../../LICENSE-APACHE)。
- **Steno 独立自研部分**：Steno v3 检索/装箱模块、D12P 读取器与推理参数、`dsh-steno-plugin`、`dsh-memory-panel`（Copyright 2026 YueNing0327）采用 [MIT + NO CLAUDE License (`MITNC-1.0`)](../../LICENSE-MITNC)。完整范围与第三方组件声明（TwinWake MIT、Ornn MIT、lunar-python/tiktoken MIT）见仓库根目录 [LICENSE](../../LICENSE) 与 [THIRD_PARTY.md](../../THIRD_PARTY.md)。

### 与上游 `@agentscope-ai/reme-dsh-plugin` 的实际区别

| 维度 | 上游 `@agentscope-ai/reme-dsh-plugin` | Steno v3（`@yuening0327/dsh-steno-plugin`） |
| --- | --- | --- |
| **包名与仓库** | `@agentscope-ai/reme-dsh-plugin`（`agentscope-ai/ReMe`） | `@yuening0327/dsh-steno-plugin`（`YueNing0327/dsh-yn-steno`） |
| **Agent 工具** | 仅 1 个 `reme_search` | 7 个职责分离的 `steno_*` 工具（记忆召回、原文关键词定位、列举、读取、原子新建、热层查看与写入），可选旧前缀 |
| **检索与预算** | 单路基础搜索 | Steno v3 四刀架构、真 `asyncio.gather` 多路并发（`query` + `queries[]`）、来源去重、严格 **4,500 Token** 原文装箱上限 |
| **写入安全** | 后端 `/save` / `/write` | 模型侧 `steno_write` 严格 OS 原子只新建（`O_CREAT\|O_EXCL` 经 `/write_create_only`，模型插件零 `/save` 调用），支持修正链元数据（`supersedes_ids`、`event_type`、`date_clue_text`） |
| **热层能力** | 无（仅会话使用指引） | 内置热层注入器（`rules.json`、`persona.json`、`public.json`）、`steno_hot` 只读查看和 `steno_hot_write` 写盘工具 |
| **桌面侧栏** | 状态与设置页 | 合并版只读多空间记忆浏览器（笔记、双链关系图、热层、服务诊断），严格 `READ_JOBS` 只读白名单 |
| **构建与安装** | 需要 TypeScript + esbuild 构建 | 纯 ESM 宿主入口（`index.mjs`）+ 免打包浏览器模块（`client.js`），托管安装使用含 wheel 的 `.tgz` |
| **切换检索路径** | 无 | 后端 `STENO_354_ENABLED=0` 关闭 3.5.4 读取分支，不恢复旧插件或数据 |

---

## 2. 安装与空间设置

在 DSH 安装包含 Python wheel 的多空间发布包。默认创建独立的 `default` 空间，不必手动引导、选端口或写 `router.cjs`。首次引导需要 Python 3.11+（含 venv 和 pip）以及依赖与模型下载源或已备好的本地缓存。

新装时下载[发布包](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/yuening0327-dsh-steno-plugin-3.5.4.tgz)，对照 [SHA256SUMS.txt](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/SHA256SUMS.txt) 核对后，在下载目录执行下方命令。Windows 可用 `Get-FileHash ./yuening0327-dsh-steno-plugin-3.5.4.tgz -Algorithm SHA256`，Linux 可用 `sha256sum ./yuening0327-dsh-steno-plugin-3.5.4.tgz`；只比对清单中同名文件的一行，不一致就停止。升级现有多库前先备份并查看[外接和回滚说明](docs/spaces-migration.md)。

```sh
dsh plugin --profile desktop add ./yuening0327-dsh-steno-plugin-3.5.4.tgz
```

先在 DSH 打开工作区，再从「插件」进入 Steno 的组件配置。在「工作区独立记忆」中按路径确认工作区，打开对应开关。工作区改名请在 DSH 中操作。开关只改变新会话归属，关闭后原库和队列保留，重开继续。侧栏「Steno」会分开显示本会话使用的库和正在只读浏览的库。

展开「自动记忆与梦境」可按库开关自动记忆、查看待处理轮数和梦境状态。托管自动记忆优先使用显式配置的对话模型。向远程模型发送自动抽取内容还需要服务端显式允许（`REME_STENO_DIRECT_ALLOW_REMOTE_MODEL=1`），仅配置地址和密钥不等于允许外发。未配置对话模型时，仅在可核实原会话、部署、账号和模型时复用宿主 DeepSeek Account。没有可用模型时，手动记忆正常，自动记忆留在本地队列或隔离区；梦境不借用会话账号。模型与队列的隐私边界请见[空间配置与数据布局](docs/spaces.md)。

### 升级后怎么确认实际运行版本

托管引导对比 wheel 内容和模型配置的签名，不只看包版本。使用 `STENO_PYTHON`、沿用手工安装的旧环境或连接外部服务时，需要单独更新服务端。多库升级时保留原 `workspaceDir` 和库映射；别为了切换 Python 而把根目录指向空库。

1. 核对安装目录 `package.json` 的包名和版本，确认 DSH 只加载一份 Steno。若热更新仍解析到旧目录，先查重复配置及后端使用的解释器，安排空闲时重启宿主，不要同时启动第二个写入器。
2. 在状态页逐库确认服务健康、地址、目录和会话归属。**健康不等于检索已预热。** 在新会话查一条已知笔记，再重复一次，分别记录冷、热耗时。
3. 需要确认模型时，查看本机后端 `/search` 响应的 `metadata.runtime_trace`，而非只看工具回给模型的正文。检查 `commit_ok`、`embedding_active`、`final_tokens`，再按下表辨认本次路径。不要公开原始响应，它可能包含私有内容。

| 观察值 | 含义 |
| --- | --- |
| `r4_model_version = 3.5.4:d2_h2:v18.1` | 本次实际走了 V18.1；`steno_354.complete_mode` 中沿用的 `v17_single_view_unified` 是路径名，不是权重版本。 |
| `r4_model_version = 3.5.4:d2_h2:cpu_w2` | 走 3.5.4 纯检索，不等同于只用 BM25。可能是场景选择；若有回退原因，查 `steno_354.fallback_reason`。 |
| 未出现上述版本 | 检查开关、向量、`steno_354.reason`（如有）和实际加载的 wheel。仅有 `reme-ai 0.4.3` 版本号不足以识别构建。 |

常见回退原因：`missing_v18_1_assets` 表示路径无效或缺文件；`no_bf16_cuda` 表示当前解释器不能使用所需 GPU；`v18_1_checksum_mismatch` 表示底座或剪枝头校验失败。先核对模型来源和安装路径，不要跳过校验。

## 3. 配置说明

默认配置是 `{}`。详见[双空间 JSON 与字段表](docs/spaces.md)、[五区外接示例](docs/spaces-migration.example.json)及[迁移和回滚工具](docs/spaces-migration.md)。旧单库连接项仅映射到默认空间。新增空间默认每 4 个有效轮次投递一次，已有显式配置继续生效。托管后端 `STENO_LIVE_BATCH_SIZE=4` 控制自动抽取每批最多合并的连续轮数，不是投递间隔。`sharedReadSpaces` 是单向授权，须显式指定 `readSpace`；不会跨库写入、切换热层或自动改道。

| 配置键 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `endpoint` | `STENO_ENDPOINT` | `自动分配` | Steno 本地 HTTP 服务地址（不允许内嵌凭据、查询参数或片段）。 |
| `authToken` | `STENO_API_TOKEN` | `""` | 旧网关的可选 Bearer 令牌。 |
| `tokenFile` | `STENO_TOKEN_FILE` | `""` | 可选令牌文件绝对路径。 |
| `tokenHeader` | `STENO_TOKEN_HEADER` | `X-ReMe-API-Token` | 携带实例令牌的 HTTP 请求头名称。 |
| `language` | `STENO_LANGUAGE` | `zh` | 宿主语言；工具指引固定中英双语。 |
| `searchLimit` | `STENO_SEARCH_LIMIT` | `18` | `steno_search` 默认返回条数（1–50）。 |
| `maxQueries` | `STENO_MAX_QUERIES` | `3` | 主问与补查合计上限（1–3）。 |
| `hotEnabled` | `STENO_HOT_ENABLED` | `true` | 是否启用热层系统提示注入（`order: 10300`）。 |
| `hotDir` | `STENO_HOT_DIR` | 自动发现 | 存放 `rules.json`、`persona.json`、`public.json` 的目录。 |
| `enableWriteTools` | `STENO_ENABLE_WRITE_TOOLS` | `true` | 关闭时不注册 `steno_write` 和 `steno_hot_write`。 |
| `enableHotTool` | `STENO_ENABLE_HOT_TOOL` | `true` | 关闭时不注册 `steno_hot` 和 `steno_hot_write`。 |
| `enableMemoryPanel` | `STENO_ENABLE_MEMORY_PANEL` | `true` | 是否同时挂载合并版只读多空间侧栏网关（`remePanel/*`）。 |
| `enableLegacyRemeAlias` | `STENO_ENABLE_LEGACY_REME_ALIAS` | `false` | 将七项工具切换为旧前缀，绝不同时注册两套。 |
| `rootAgentsOnly` | `STENO_ROOT_AGENTS_ONLY` | `true` | 设为 `true` 时禁止子 Agent 调用记忆工具。 |

---

## 4. 7 个 `steno_*` 工具参考

| 工具名 | 职责定位 | 读写权限 | 后端接口 | 核心特性 |
| --- | --- | --- | --- | --- |
| `steno_search` | 长期记忆语义召回 | 只读 | `/search` | 支持主查询 `query`（固定保留为 `q_0`）与可选 `queries[]` 多路并发补查；合并去重并保留来源，每次请求只返回 1 份不超过 **4,500 Token** 的记忆包。 |
| `steno_find` | 摘要/笔记字面关键词定位 | 只读 | `/list` + `/load` | 逐文件字面子串匹配并返回 `[path:Lline]` 上下文片段；**绝不**调用 `/search` 或记忆装箱。 |
| `steno_list` | 列出工作区记忆文件 | 只读 | `/list` | 支持相对目录前缀与 `limit`（1–500），截断时明确提示。 |
| `steno_load` | 按路径读取完整记忆正文 | 只读 | `/load` | 严格路径穿越校验；受宿主 `loadMaxChars` 限制（最高 524,288 字符）。 |
| `steno_write` | 仅新建 `.md` 笔记，默认仅索引 `daily/` 和 `digest/`，请查看回执的 `indexed` 字段。 | 仅新建 | `/write_create_only` | 服务端 OS 原子 `O_CREAT\|O_EXCL`（同名返回 `409`，绝不覆盖）；支持以上两种写法，支持修正链元数据（`supersedes_ids`、`event_type`、`date_clue_text`、`status`）。 |
| `steno_hot` | 查看磁盘上已发布的热层 | 只读 | 本地磁盘（`hotDir`） | 只读展示磁盘中的 `persona`、`rules`、`public` 热层内容；可传 `query` 过滤，不写盘。 |
| `steno_hot_write` | 原子更新热层 | 写入 | 本地磁盘 | 需同时开启热层和写入工具；保留当前会话快照。 |

**写笔记还是改热层？** 一次性的项目决定用 `steno_write`，经常适用的规则才用 `steno_hot_write`。后者默认 `upsert`，也支持 `remove`、`rollback`。写后用 `steno_hot` 按 ID 复核；写入不会刷新已注入的会话快照，新会话才会自然载入。热层关闭、只读或 `hotDryRun` 时拒绝写入。发布器管理的共享池只允许对 `additionalRules` 做 `rules/upsert`。

同一会话每累计 12 条已核验新建的笔记回执，DSH 会在轮次结束时做本地重复检查。若发现相似项，只在该库 `control/` 下写出 `steno-review-*.json` 供复核，不自动合并或删除笔记。

> **旧调用兼容**：如需兼容历史工作流中的 `reme_search`，可在配置中开启 `enableLegacyRemeAlias: true`（或设置 `STENO_ENABLE_LEGACY_REME_ALIAS=1`）。七项工具统一切换前缀；先停用旧插件，遇同名注册拒绝加载。配置显式值优先于环境变量。

---

## 5. 硬件与 0.6B v2 向量模型要求

- **操作系统**：Windows 10/11（x64，PowerShell 5.1+）、Linux（x64/arm64）或 macOS。
- **运行环境**：Node.js `>= 20.0.0`（已在 Node 22 / 24 验证），Python `>= 3.11`（3.11–3.14）。
- **向量模型**：默认 `YueNing0327/steno-qwen3-embedding-0.6b-v2-mrl`（约 1.2 GB）。托管模式用 `STENO_MODEL_CACHE_DIR` 指定缓存，默认 `~/.cache/steno/models`。首次安装依赖或校验模型失败可能阻止启动，先查运行根的 `steno-bootstrap.log`，不要假设一定会转成 BM25。
- **可选 GPU 重排**：插件包含句级剪枝头，不含完整的 V18.1 微调底座。它不是向量模型，也不能用未微调的同名底座替代。将完整模型目录（含配置、分词器和权重）放到 `~/.steno/models/qwen3-reranker-0.6b-v18.1`，或让后端的 `STENO_354_BACKBONE_DIR` 指向其绝对路径。运行时核对 `model.safetensors` 的 SHA-256：`6307d6d4f05ff1abcb77daf262ca8be48aae4d70bed9b229251a2152aa75e558`。 [下载 V18.1 微调权重](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/qwen3-reranker-0.6b-v18.1.zip)（约 1.2 GB，[SHA-256](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/qwen3-reranker-0.6b-v18.1.zip.sha256)）。解压后重启后端。
- **用途限制**：V18.1 微调使用了 MS MARCO 数据。[微软的数据使用条款](https://github.com/microsoft/msmarco/blob/master/README.md#terms-and-conditions)将该数据集的用途限定为非商业研究，因此本项目将这份微调权重的用途也限定为非商业研究。这个限制不来自 [Qwen 底座](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)的 Apache 2.0 许可。
- **检查 GPU 环境**：托管引导在未指定 `PIP_INDEX_URL` 时默认从 CPU 源安装 PyTorch。用实际后端的 Python 执行下列命令。两项都应为 `True`；否则不会走 V18.1。只安装显卡驱动或只在系统 Python 中安装 CUDA 版 PyTorch 不够。
- **离线或自备环境**：在独立虚拟环境准备匹配的发布 wheel、依赖和本地向量模型，让 `STENO_PYTHON` 指向解释器绝对路径。这会跳过托管引导；后续更新 wheel 也由你负责。多库可共享向量服务，不代表共享重排模型或可跨库读取。

```sh
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

---

## 6. 权限、隐私与数据目录

各空间独立使用记忆、索引、热层、令牌、自动记忆队列和任务状态。首次准备环境可能下载运行依赖和模型；配置远端向量或对话模型会把相应文本交给该提供者。面板只读，设置页通过宿主保存配置。详见[执行与数据边界](docs/spaces.md#执行与数据边界)。

## 7. 升级与回退

仅需停用 GPU 重排时，设置 `STENO_354_V17_SENT_PRUNER=0`；仅需退出 3.5.4 读取分支时，设置 `STENO_354_ENABLED=0`。都要让实际后端进程读到设置并重新启动。两者都不是降级安装。

回退整版时，先保留旧配置、启动器和离线数据副本，停用旧采集并核实原队列。不要让两套后端共写同一目录。卸载只停止托管进程，不删除笔记或模型。回退前核对新增数据，按[迁移说明](docs/spaces-migration.md)恢复原配置。
