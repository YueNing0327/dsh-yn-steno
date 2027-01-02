# 在 Claude Code 中使用 Steno

[English](./README.md)

插件通过共用的 Node stdio 桥，最多暴露七项核心工具（3.5.4），不透传全部服务端任务。它不读 Codex 会话，
不启动后端或定时器，不自动采集对话。

先按[安装指南](../dsh/README_ZH.md)另行启动 Steno 3.5.4 本地后端。按[工作区示例](../codex/README_ZH.md#绑定工作区)
配置由操作者保管的 JSON 注册表，令 `STENO_REGISTRY` 指向其绝对路径。
从正确的工作区启动宿主。按宿主真实 cwd 绑定；未绑定或故障时报错，不换库。

宿主需要 Node.js 22.17+。从 [v3.5.4 源码](https://github.com/YueNing0327/dsh-yn-steno/tree/v3.5.4) 根目录构建到尚不存在的绝对路径：

```sh
node integrations/claude_code/build.mjs /absolute/path/steno-market
```

在 Claude Code 中安装生成目录，不直接安装仓库：

```text
/plugin marketplace add /absolute/path/steno-market
/plugin install steno@steno-marketplace
```

切换前排空旧队列、停用旧采集器。代码更新后重新构建并连接；注册表变更后重连 MCP。可用 `steno_list` 只读验证服务连接，工具清单本身不代表绑定成功。

`steno_search` 保留用户原始核心问题，必要时中性补查。用 `steno_list`、`steno_find`、`steno_load`
核对原文。`steno_hot` 查已发布的热层。`steno_write` 仅新增，更正用 `metadata.supersedes_ids` 关联旧记录。

只有热层与写入工具均启用且当前空间可写时，才可用 `steno_hot_write` 写常驻偏好。直接用 `steno_hot` 核对磁盘结果；这两项操作仍需有效的本地绑定及令牌，但不依赖 HTTP 服务在线。发布器管理的共享池只允许按已配置的发布策略新增或更新附加规则。**此适配器没有自动注入热层的 Hook**，不会把新值插入当前或后续对话。

`STENO_ENABLE_LEGACY_REME_ALIAS=1` 临时替换前缀，不同时暴露两套工具。

在 `integrations/codex` 执行 `npm test` 可测两端打包后的 stdio。此处只作隔离协议验证，
不是 Claude Code 本机宿主联调。旧 Python 实现保留兼容回归，不进入 Steno 安装包。
