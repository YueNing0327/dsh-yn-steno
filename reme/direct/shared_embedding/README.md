# `reme.direct.shared_embedding` — 本机共享 0.6B 推理端与 Steno 3.5.1 路由接入说明

本模块提供**单进程共享、CPU fp32、1024 维强绑定指纹**的本机 0.6B 向量推理服务端与 Steno 3.5.1 生产路由接入函数，供：
1. **3.5.1 实时查询**（`search` / `vector_search` / `node_search` / `twinwake.search`）
2. **3.5.1 后续增量写入与补齐**（`update_index_step` / `upsert` / `reindex` / `backfill` / `proactive_topics_step`）
3. **离线影子索引批量构建**（同伴 `reme.direct.vector_migration`）

统一复用同一本机 0.6B 进程（五空间共享一进程、数据完全隔离），同时**保留旧 4B（端口 `18883`）不修改线上，断线严格 fail-closed 禁止静默回落 4B**。

---

## 1. 正式编码契约（强绑定，不可旁路）

| 项目 | 强制值 |
| --- | --- |
| 主索引维度 | **`1024`**（显式禁用 `512` 旁路，服务端/客户端/适配器三重拒绝） |
| 权重目录（默认） | `~/.steno/models/qwen3-0.6b-v2-mt-mrl` |
| 权重 SHA-256（`model.safetensors`） | `3322a67a21d9d3b6e91b27367a149b8b49b0e4e876e33953dab4b4854a70bdac` |
| 查询前缀 `QUERY_INSTRUCT` | 与 `local_hf_as_embedding.py` 逐字一致（含 `\nQuery: ` 换行与尾空格），**仅 query 加一次（幂等）**，doc **无前缀** |
| 空串/空白兜底 | `strip()` 后为空时回退 `" "`（query 为 `QUERY_INSTRUCT + " "`） |
| 分词与池化 | `padding_side="left"`、`truncation=True`、`max_length=1024`、**不额外加 EOS**、`last_token` pooling、`float32` L2 归一化 |
| 设备与精度 | 强制 **`cpu` + `float32`**（禁止占 GPU，不碰训练进程，禁用 bf16/fp16） |
| 监听端口 | 独立可配置回环端口（默认 `18906`，硬拒绝旧 4B 端口 `18883`） |

服务端在 `/health` 与每次 `/v1/embed` 响应体及响应头（`X-Steno-Model-Fingerprint`、`X-Steno-Weights-SHA256`）均返回完整契约指纹；客户端在握手和每次响应双向核验，任何不匹配立即抛 `SharedEmbeddingFingerprintError`。

---

## 2. ReMe 3.4.1 实际查询 / 文档路由审计结论（为什么必须启动前绑定）

经逐一核查 ReMe 3.4.1 实装包与 `repo/reme/` 的真实调用链：

1. **避免启动期请求先流向旧 `18883`**：
   - `Application._start()` 会立即执行 `LocalFileStore._start()` → `_start_embedding_backfill()` → `LocalEmbeddingStore.health_check()` → `as_embedding(["ping"])`，随后执行 `recover_watched_index()` → `update_index_step` → `upsert()` → `_embed_pending()`。
   - 若等到 `app.start()` 之后再替换 `as_embedding`，启动期健康检查和增量索引请求会**先流向环境变量里的 `EMBEDDING_BASE_URL`（旧 `18883`）**。
   - 因此必须使用 `create_shared_embedding_application(...)` 或在 `await app.start()` **之前**调用 `bind_shared_embedding_to_app(app, client_config)`；同时 `resolve_shared_embedding_app_config()` 会清洗 `EMBEDDING_BACKEND` / `EMBEDDING_BASE_URL` 并防止缺 `torch` 时 `_apply_local_hf_embedding_fallback` 误删 `embedding_store`。
2. **必须 `supports_query_prefix = True`（不能复用 `OpenAIAsEmbedding`）**：
   - `LocalEmbeddingStore.get_embeddings()` 仅当 `getattr(self.as_embedding, "supports_query_prefix", False)` 为真时，才把 `is_query=True` 透传给 `as_embedding`，并为查询缓存加 `"__query__\x1f"` 前缀隔离。
   - 原生 `OpenAIAsEmbedding` 未声明该标记，会导致查询丢失 `QUERY_INSTRUCT` 且与文档缓存键冲突。
   - `SharedEmbeddingAsEmbedding` 显式声明 `supports_query_prefix = True`，保证：
     - **查询路径**（`LocalFileStore._get_query_embedding` → `vector_search` / `score_search_candidates` / `twinwake.search._encode_query` / `VectorSearchStep` / `NodeSearchStep`）全部走 `input_type="query"`；
     - **文档路径**（`UpdateIndexStep` / `LocalFileStore._embed_pending` / `_backfill_missing_embeddings_inner` / `ReindexStep` / `ProactiveTopicsStep`）全部走 `input_type="document"`；
     - 持久化 `.npz` 缓存按 `vector_space_id` 自动落入独立文件，绝不与旧 4B 缓存混读。

---

## 3. 启动单进程本机共享 0.6B 服务（供五空间共享）

先准备一个仅本机可读的本地令牌文件（>= 32 字符可见 ASCII，勿写入仓库或日志）：

```powershell
# 示例：启动独立端口 18906（不触碰旧 18883，不占 GPU）
python -m reme.direct.shared_embedding.server `
  --host 127.0.0.1 `
  --port 18906 `
  --model-dir "$HOME/.steno/models/qwen3-0.6b-v2-mt-mrl" `
  --token-file "<path-to-local-token-file>" `
  --allowed-spaces "space-1,space-2,space-3,space-4,space-5"
```

旧安装如使用其他权重目录，请设置 `STENO_SHARED_EMBEDDING_MODEL_DIR`；向量迁移使用 `STENO_VECTOR_06B_MODEL_PATH` 指向相同目录，无需移动权重。

环境变量方式（仅读取专用 `STENO_SHARED_EMBEDDING_*`，**绝不读取** `OPENAI_BASE_URL` / `EMBEDDING_BASE_URL`）：
- `STENO_SHARED_EMBEDDING_URL`（或 `STENO_SHARED_EMBEDDING_HOST` + `STENO_SHARED_EMBEDDING_PORT`）
- `STENO_SHARED_EMBEDDING_TOKEN_FILE`（推荐）或 `STENO_SHARED_EMBEDDING_TOKEN`
- `STENO_SHARED_EMBEDDING_MODEL_DIR`
- `STENO_SHARED_EMBEDDING_WEIGHTS_SHA256`

---

## 4. 生产接入示例

### 4.1 Steno 3.5.1 查询 + 增量写入（启动前绑定，零泄漏至 `18883`）

```python
from reme.direct.shared_embedding import (
    SharedEmbeddingClientConfig,
    create_shared_embedding_application,
)

client_cfg = SharedEmbeddingClientConfig.from_env(
    space_id="space-1",
    endpoint="http://127.0.0.1:18906",
    token_file="/path/to/local.token",
)

app = create_shared_embedding_application(
    client_cfg,
    resolve_kwargs={
        "log_config": False,
        "workspace_dir": "/path/to/space-1/memory",
        "service": {"host": "127.0.0.1", "port": 19001, "mcp_enabled": False},
    },
    verify_on_start=True,  # 启动时即校验 0.6B 权重指纹
)
await app.start()
# 此时所有 search / vector_search / update_index_step / backfill 均直连 18906（0.6B 1024-d）
# 若 18906 断线：直接报错/标记 embedding_store unhealthy，绝不回落 18883（4B）
```

若未来接入 DSH `managed_backend.py`（当前不改实装），可在 `build_managed_app()` 构造 `Application(**config)` 之后、`service.build_service(...)` / `uvicorn.serve(...)` 触发 `app.start()` 之前，调用：

```python
bind_shared_embedding_to_app(app, client_cfg, verify_on_start=True)
```

### 4.2 同伴 `reme.direct.vector_migration` 离线影子索引批量构建

同步调用（推荐离线脚本直接复用，自动按 `max_batch_size` 与 `max_total_chars` 切片并强校验指纹）：

```python
from reme.direct.shared_embedding import (
    SharedEmbeddingClientConfig,
    create_sync_shared_embedding_client,
)

cfg = SharedEmbeddingClientConfig(
    endpoint="http://127.0.0.1:18906",
    token=token,  # 或 SharedEmbeddingClientConfig.from_env(token_file=..., space_id="space-1")
    space_id="space-1",
)

with create_sync_shared_embedding_client(cfg) as client:
    health = client.verify_server()  # 强校验 SHA-256、1024-d、cpu/fp32 与模型指纹
    doc_matrix = client.embed_documents_numpy(chunk_texts, batch_size=32)  # shape (N, 1024), float32, L2
    q_vec = client.embed_query_numpy("用户上次提到的会议时间是什么？")      # shape (1024,), float32, L2
```

异步调用可用 `create_shared_embedding_client(cfg)`（`async with` + `await client.embed_documents_numpy(...)`）。

### 4.3 五空间共享单进程 + 严格数据隔离

```python
from reme.direct.shared_embedding import (
    SharedEmbeddingClientConfig,
    SpaceIsolatedSharedEmbeddingPool,
)

base_cfg = SharedEmbeddingClientConfig(endpoint="http://127.0.0.1:18906", token=token)
pool = SpaceIsolatedSharedEmbeddingPool(
    base_cfg,
    allowed_spaces=("space-1", "space-2", "space-3", "space-4", "space-5"),
)
# 每个空间获得独立 client/adapter（独立 space_id，服务端无跨空间文本/向量缓存）
space1_cfg = pool.config_for_space("space-1")
space2_client = pool.get_sync_client("space-2")
```

---

## 5. 安全与运维约束清单

- **仅本机回环**：服务端仅允许绑定 `127.0.0.1` / `::1`，校验对端 IP、校验 `Host` 防 DNS 重绑定、拒绝带 `Origin` 的浏览器跨域请求、全程 `X-Steno-Embedding-Token` / `Bearer` 常量时间鉴权。
- **严控请求大小**：流式字节上限（默认 2 MiB，含分块传输防绕过）、单批条数上限（默认 64）、单条字符上限（默认 32,768）、总字符上限（默认 262,144）、并发上限（默认 16，超载快失败 `503`）。
- **零正文落日志**：服务端与客户端日志及错误响应仅记录 `request_id`、`space_id`、`input_type`、`batch_size`、`total_chars`、`elapsed_ms`、`error_code`，**永不输出用户文本、向量或令牌**。
- **离线测试与真实模型分工**：本包自带 `DeterministicStubEngine` 离线确定性轻桩测试（不加载 `torch`、不加载真实权重、不碰 GPU）；真实 0.6B CPU 推理验证由同伴 `vector_migration` 侧执行，避免重复加载。