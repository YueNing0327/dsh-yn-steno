# Steno for Google Antigravity

[English](./README.md)

面向 Google Antigravity（反重力）的原生插件：复用共享的 `@steno/client-core` MCP 桥接（最多七个 `steno_*` 工具），并在插件根目录提供 `hooks.json` 自动挂载 Steno 热层。

## 为什么需要 `hooks.json`

反重力原生插件严格从插件根目录读取 `<plugin_dir>/hooks.json`。此前纯 MCP 壳缺少 `hooks.json`，且 `steno_hot` 为懒加载工具，导致新会话默认看不到热层人物画像、软规矩和公共记忆。

本插件包含：

- **`plugin.json`**：反重力原生插件清单。
- **`mcp_config.json`**：Stdio MCP 配置，暴露七个 `steno_*` 工具（`steno_search`、`steno_load`、`steno_write`、`steno_hot_write` 设为 eager，`steno_find`、`steno_list`、`steno_hot` 按需加载）。`steno_hot_write` 仅将热层变更原子落盘，不刷新当前会话已注入上下文与前缀缓存，留待下次新会话自然生效。
- **`hooks.json` + `hooks/inject.mjs`**（单会话仅注入一次）：
  - `SessionStart`：开会话时按反重力严格 protojson 协议（`injectSteps[{ systemMessage: { systemMessage } }]`）自动注入一次当前绑定空间的已发布热层，并记录 `{ injected: true, binding }`。
  - `PreInvocation`：在 `invocationNum !== 0` 时零 I/O 快路径跳过；仅在 `SessionStart` 未触发或上次瞬时失败时于首次 `invocationNum === 0` 兜底补注一次，注入成功后本会话后续轮次永不复注（零网络 I/O）。

## 构建与安装

先按[安装指南](../dsh/README_ZH.md)准备 Steno 3.5.4 后端，按[工作区示例](../codex/README_ZH.md#绑定工作区)配置外接注册表。反重力插件不启动后端，也不自动上传对话。

在 [v3.5.4 源码](https://github.com/YueNing0327/dsh-yn-steno/tree/v3.5.4) 根目录使用 Node.js 22.17+ 构建到一个**全新的绝对路径目录**（如需替换 `~/.gemini/config/plugins/steno`，请先备份旧目录）：

```sh
node integrations/antigravity/build.mjs /absolute/path/to/plugins/steno \
  --registry /absolute/path/to/steno/registry.json
```

生成的 MCP 命令含安装目录的绝对路径，不要构建后再移动。重新加载插件并重连 MCP；用 `steno_list` 验证后端，用 `steno_hot` 核对本地热层。后者成功不代表服务在线。若启用了多个空间，先确认工具和 Hook 指向同一个库，再尝试写入。

可选参数：

- `--registry <abs-path>`：将 `STENO_REGISTRY` 写入 `mcp_config.json`；当系统环境变量未设置 `STENO_REGISTRY` 时，`hooks/inject.mjs` 也会自动读取同目录 `mcp_config.json` 中的该配置。
- `--default-workspace <abs-path>`：多库时建议省略。MCP 进程的工作目录未绑定时会尝试此默认工作区；Hook 仅在没有工作区路径且 `cwd` 为空或为用户主目录时才尝试它。两者都优先使用已匹配的目录。
- `--node <path>`：指定写入 `mcp_config.json` 和 `hooks.json` 的 Node 可执行路径（默认使用 `process.execPath`）。
- `--legacy`：切换为临时 `reme_*` 兼容前缀（`STENO_ENABLE_LEGACY_REME_ALIAS=1`）。

## 安全与隔离边界

- `steno_write` 只新建笔记；`steno_hot_write` 修改当前空间的常驻偏好。热层读写仅访问本地磁盘，仍须通过注册表、令牌和目录校验。只读空间或 `hotDryRun` 不可写热层；发布器管理的共享池仅可按发布策略新增或更新附加规则。
- 遵循 `rootAgentsOnly`（子代理事件 `rootConversationId !== conversationId` 时跳过注入）、`hotEnabled`、`enableHotTool` 与 `hotDryRun`。
- Hook 无法确定绑定、发现多个匹配空间且 `cwd` 无法消歧、检测到绑定变化或读取失败时，跳过注入并返回 `{}`，不阻塞对话。
- 状态文件为 `steno-hooks/<conversationId>.json`，仅记录 `injected` 与 `binding` 哈希。父目录依次取 `STENO_ANTIGRAVITY_STATE_DIR`、`PLUGIN_DATA` 或 `~/.gemini/antigravity/plugin_data/steno`。

## 运行测试

```sh
cd integrations/antigravity
npm test
```
