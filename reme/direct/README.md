# `reme.direct` — 写端契约（面向 Steno 3.5.4 读端）

本包为 Steno 3.5.4 内置的五字段长期摘要直写与受保护重整实现（代码见 [store.py](store.py)、[reextract.py](reextract.py)、[steps.py](steps.py)、[model_bridge.py](model_bridge.py)）。读端只消费已提交的受授权笔记与元数据，不改写原始对话或自建独立版本链。

**这里讲的是自动摘要，不是所有写操作。** 主会话调用 `steno_write` 创建普通笔记，`steno_hot_write` 更新本地热层；两者都不等于从原话中抽取下述结构化动作。参见[三种入口的区别](../../docs/steno/architecture.md#write)。

## 1. 工作区路径（Workspace-Relative POSIX）

| 类别 | 路径规范 | 语义与不变式 |
| --- | --- | --- |
| 原话真源 | `session/dialog/<session_id>.jsonl` | 逐行 JSONL 原文（LF 分行，1-based 行号）；永不因摘要变更或撤回被修改；兼容 3.4.1 `AgentScope Msg`（无时区/带偏移/毫秒时间戳、旧 ID `id`/`msg_id`/`message_id`/`messageId`/`uuid`、`text`/`input_text` 块，剔除 `tool_result`/`thinking`/`hint`/base64）。 |
| 长期摘要 | `digest/direct/<YYYY-MM-DD>/<slug>-<hash12>.md` | 每项创建独立的 Markdown 笔记，关闭前驱时可更新前驱文件头状态，不覆盖原正文。带 `managed_by: steno-direct-v1` 与 `source_origin: authorized_transcript`。 |
| 每日索引（可选） | `daily/<YYYY-MM-DD>.md` | 仅在 `<!-- notes:auto --> ... <!-- /notes:auto -->` 内列出指向 `digest/direct/...` 的长摘要指针；保留区块外手写内容；**不生成** `daily/<YYYY-MM-DD>/<session>.md` 独立会话摘要。 |
| 写端状态 | `metadata/direct_memory/{policy.json, relations.json, queue/, previews/, jobs/, backups/, locks/}` | 机控账本与撤回策略；读端不写此目录。 |

## 2. 覆盖 / 确认 / 新增语义（Frontmatter 契约）

所有长期摘要均包含公共字段：`schema_version`、`record_id`、`managed_by`、`source_origin`、`item`、`five4_item`、`op`、`five4_op`、`status`、`known_at`、`timestamp`、`session_id`、`domain`、`publish_seq`、`revoked`、`src`、`request_sha256`。`reme/config/default.yaml` 已将检索相关字段投影到 chunk metadata。

| 类别 | `op` | `five4_op` | `supersedes_ids` / `five4_target` / `target` | 关联字段 | 被指向前驱 `status` | 读端解释 |
| --- | --- | --- | --- | --- | --- | --- |
| **新增（独立）** | `new` | `new` | **不输出** | 无 | — | 新建独立事项（`status: active`）。`none` 不落盘 `.md`（仅记账 `noop`）。 |
| **确认 / 补充（非覆盖）** | `add` / `confirm` | `add` / `confirm` | **严禁输出**（避免 `five4_engine` 误判覆盖） | `related_target_path`（工作区相对路径）、`related_target_id`、正文 `- related: [[<rel_path>]]` | 保持 `active` | 对前驱的补充或确认，**不取代**前驱笔记。 |
| **覆盖 / 变更** | `edit` / `replace` | `edit` / `replace` | 均为前驱的**工作区相对路径**（`supersedes_ids: [<rel_path>]`） | `target_record_id`、正文 `- target: [[<rel_path>]]` | `superseded` | 新笔记取代前驱；读端按 `by_path` 解析 head 链。 |
| **取消 / 放弃** | `cancel` / `drop` | `cancel` / `retract` | 均为前驱的**工作区相对路径**（`supersedes_ids: [<rel_path>]`） | `target_record_id`、正文 `- target: [[<rel_path>]]` | `cancelled` / `dropped` | `drop` 将 `five4_op` 映射为 `retract`，提醒/到期引擎静默该事项；前驱标记为被取代。 |

### 3.5.4：五个必填字段之外，还能记录什么？

抽取动作的必填键仍是 `item`、`text`、`target`、`op`、`src`。表中的字段均可省略，旧摘要不会因为缺少它们而自动失效。模型提出动作后，[写入校验器](./_vendor/steno_direct/ingest.py)解析前驱和来源，再由 [store.py](./store.py) 写入文件头。

| 动作字段 | 笔记字段 | 作用与边界 |
|---|---|---|
| `ent` 或 `entities` | `entities` | 只取一种写法；过滤泛词、去重后最多 5 个具体实体。 |
| `ev` | `ev` | 稳定的事件键，最多 40 字。关联的前驱已有事件键时继承原键，避免改期后变成两件事。 |
| `due` | `due` | 明确的日程日期 `d` 和状态 `s`，可附上次日期 `prev`。日期为 `YYYY-MM-DD`，状态为 `active`、`rescheduled`、`cancelled` 或 `done`。 |
| `fc` | `fc` | 分类：`due`、`pref`、`rule`、`fact`、`rel` 或 `log`。未指定且无可继承分类时，有到期信息的条目归为 `due`。 |
| `ot` | `ot` | 原始轮次线索，正整数去重排序；移除未来轮次，结构化记录补入当前有效轮次。不能据此替代下一节的来源指针。 |

例如，蓝箱原定 1 月 8 日发运，用户改到 1 月 11 日。已绑定原计划的 `edit` 动作带入新日期和 `active` 时，写端会识别改期并补上原日期：

```yaml
due:
  d: "2027-01-11"
  s: rescheduled
  prev: "2027-01-08"
```

随后若收到 `cancel` 且未另给日期，写端沿用前驱的 1 月 11 日并记为 `cancelled`。这是事项状态，不是删除原始对话，也不是已经发送提醒的证明。参见[改期、取消与切块测试](../../tests/unit/test_steno_write10_v4_direct.py)。

## 3. 原话溯源（`src`）

- Frontmatter：`src` 为非空对象数组，每项固定结构：
  ```yaml
  src:
    - session_id: "<session_id>"
      path: "session/dialog/<session_id>.jsonl"
      line: 1            # 1-based LF 行号
      msg_id: "<id>"     # 依次取 id / msg_id / message_id / messageId / uuid，否则 <session_id>-L<line>
      sha256: "<hex64>"  # sha256(f"{session_id}|{line}|{msg_id}|{spoken_iso}|{text}")
      turn_seq: 1
  ```
- 正文同步附 `- src: [[session/dialog/<session_id>.jsonl]]#L<line> (\`<msg_id>\`, sha256:\`<prefix12>\`)`。
- 写端在提交与重整校验阶段均核验 `src` 指针与磁盘原文逐行匹配；仅 `role == "user"` 且非 `reme-memory` 回流内容可作为授权来源。

### 为什么一条笔记会有两个时间？

[DSH 采集器](../../integrations/dsh/plugins/dsh-steno-plugin/package/lib/auto-memory.mjs)的 `autoMemoryInterval` 管投递节奏；[后端](./store.py)的 `STENO_LIVE_BATCH_SIZE` 管一次自动抽取最多合并几轮。[托管启动器](../../integrations/dsh/plugins/dsh-steno-plugin/package/lib/backend.mjs)默认给后者设为 4，空间默认投递间隔也是 4，二者可以独立配置。直接运行 Python 后端、未设批大小时按 1 处理。并非每次都等满四轮：切换会话或获知时间倒退时，写端会拆批。

合批抽取仍逐轮验证 `src`。例如第 5 至第 8 轮一起抽取，第 5 轮产生的笔记保留该轮发言时间 `timestamp` 和原话指针，但 `known_at`、`publish_seq` 取批末第 8 轮的值。因此，复盘第 6 轮时不能把批末才发布的摘要当作当时已知。参见[合批回归测试](../../tests/test_353_live_batch_extraction.py)。

## 4. 授权、撤回与边界约束

- **L0 读端准入**：
  1. 排除 `revoked: true`、`status: revoked` 或命中所绑定空间 `metadata/direct_memory/policy.json`（`revoked_sessions` / `revoked_msg_ids` / `revoked_turn_keys` / `revoked_record_ids`）的摘要与原文；
  2. 强制 `timestamp <= now` 且 `known_at <= now`，拒绝未来时间泄露；
  3. 仅同空间（`spaceId` + `workspace_dir` 容器内）读取，拒绝符号链接和路径逃逸；
  4. 无源手写笔记（无 `managed_by: steno-direct-v1` 或无有效 `src`）与历史 `daily/<date>/*.md` 属于受保护笔记，重整与回滚永不改写。
- **公开写端安全边界**：
  - `auto_memory` / `direct_auto_memory` / `direct_reextract` / `direct_queue` 仅接受白名单参数，拒绝客户端传入 `synthetic`、`extractor`、`receipts`、`syntheticReceipts`、`submit_receipt`、假模型或策略覆盖；
  - 远程重抽（`mode=model` 与 `mode=llm`）及远程补跑均要求**服务端授权 + 显式布尔 `confirmRealModel: true`**；
  - 禁止局部重整（`includeSessions` / `cutoffTime`）与 0 条授权清空；
  - 切换（swap）前与回滚（rollback）前均在 `workspace_mutation_lock` 下校验实时工作区状态摘要，并发新增摘要、原话或撤回时 fail-closed 中止，不吞新数据，失败/仅入队绝不伪报完成或 100% 进度。
