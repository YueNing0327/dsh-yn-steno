# Steno for Google Antigravity

[English](./README.md)

面向 Google Antigravity（反重力）的原生插件：复用共享的 `@steno/client-core` MCP 桥接（七个 `steno_*` 工具），并在插件根目录提供 `hooks.json` 自动挂载 Steno 热层。

## 为什么需要 `hooks.json`

反重力原生插件严格从插件根目录读取 `<plugin_dir>/hooks.json`。此前纯 MCP 壳缺少 `hooks.json`，且 `steno_hot` 为懒加载工具，导致新会话默认看不到热层人物画像、软规矩和公共记忆。

本插件包含：

- **`plugin.json`**：反重力原生插件清单。
- **`mcp_config.json`**：Stdio MCP 配置，暴露七个 `steno_*` 工具（`steno_search`、`steno_load`、`steno_write`、`steno_hot_write` 设为 eager，`steno_find`、`steno_list`、`steno_hot` 按需加载）。`steno_hot_write` 仅将热层变更原子落盘，不刷新当前会话已注入上下文与前缀缓存，留待下次新会话自然生效。
- **`hooks.json` + `hooks/inject.mjs`**（单会话仅注入一次）：
  - `SessionStart`：开会话时按反重力严格 protojson 协议（`injectSteps[{ systemMessage: { systemMessage } }]`）自动注入一次当前绑定空间的已发布热层，并记录 `{ injected: true, binding }`。
  - `PreInvocation`：在 `invocationNum !== 0` 时零 I/O 快路径跳过；仅在 `SessionStart` 未触发或上次瞬时失败时于首次 `invocationNum === 0` 兜底补注一次，注入成功后本会话后续轮次永不复注（零网络 I/O）。

## 构建与安装

需宿主具备 Node.js 22.17+。构建到一个**全新的绝对路径目录**（如需替换 `~/.gemini/config/plugins/steno`，请先备份旧目录）：

```sh
node integrations/antigravity/build.mjs /absolute/path/to/plugins/steno \
  --registry /absolute/path/to/steno/registry.json \
  --default-workspace /absolute/path/to/default/workspace
```

可选参数：

- `--registry <abs-path>`：将 `STENO_REGISTRY` 写入 `mcp_config.json`；当系统环境变量未设置 `STENO_REGISTRY` 时，`hooks/inject.mjs` 也会自动读取同目录 `mcp_config.json` 中的该配置。
- `--default-workspace <abs-path>`：可选兜底工作区，仅在 MCP 进程启动目录非已绑定工作区，或反重力开启无工作区空白会话时生效；绝不覆盖已绑定工作区，也绝不跨无关工作区串库。
- `--node <path>`：指定写入 `mcp_config.json` 和 `hooks.json` 的 Node 可执行路径（默认使用 `process.execPath`）。
- `--legacy`：切换为临时 `reme_*` 兼容前缀（`STENO_ENABLE_LEGACY_REME_ALIAS=1`）。

## 安全与隔离边界

- 复用 `steno-core` 的 `openRegistry` 与 `steno_hot`：同样校验 `registry.json`、实例令牌、后端健康状态与热层目录防符号链接/硬链接。
- 遵循 `rootAgentsOnly`（子代理事件 `rootConversationId !== conversationId` 时跳过注入）、`hotEnabled`、`enableHotTool` 与 `hotDryRun`。
- 未绑定工作区、多空间未消歧窗口、重定向路径或会话中途切换绑定均 fail-closed；本地或后端异常时静默返回 `{}`（fail-open），绝不阻塞用户对话、不回显提示词或泄露路径凭证。
- 状态仅保存在 `PLUGIN_DATA/steno-hooks/<conversationId>.json`（仅记录 `injected` 与 `binding` 哈希），不信任 stdin 传入的文件路径。

## 运行测试

```sh
cd integrations/antigravity
npm test
```
