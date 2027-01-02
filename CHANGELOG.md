# Steno

## [3.5.4](https://github.com/YueNing0327/dsh-yn-steno/releases/tag/v3.5.4) · 2027-01-02

- 读取：统一候选池，调整重排融合和尾部填充，限制补充匹配句。独立的 V18.1 重排底座可选，未随插件打包。
- 写入：新增到期与事件元数据，限制实体和事件膨胀。支持 `steno_hot_write`，磁盘更新不刷新当前会话的热层快照。
- 升级：请备份现有库，安装[完整发布包](integrations/dsh/README_ZH.md)。ReMe 仍为 0.4.3，请按附件校验和区分构建。
- Retrieval: unified candidate selection, rerank score alignment and bounded sentence refill. The optional fine-tuned V18.1 backbone is not bundled.
- Writing: due/event metadata, entity guards and atomic hot-layer updates. See the [upgrade guide](integrations/dsh/README.md).

## [3.5.1](https://github.com/YueNing0327/dsh-yn-steno/releases/tag/v3.5.1) · 2026-12-28

- DSH 托管后端默认启用新版检索，包含 D2_H2 重排权重，调整证据装入顺序与到期提示。
- 自动记忆改用五字段直写，移除旧写入和二次蒸馏流程。升级现有库前请先备份。
- DSH、Antigravity 与 Codex 客户端同步至 3.5.1。参见[安装说明](integrations/dsh/README_ZH.md)。

### English

- Enabled the new retrieval stack by default in the managed DSH backend, bundled D2_H2 weights and revised evidence packing and due-date hints.
- Replaced legacy writes and distillation with direct five-field memory writes. Back up existing libraries before upgrading.
- Updated DSH, Antigravity and Codex clients to 3.5.1. See the [installation guide](integrations/dsh/README.md).

## 3.4.1 · 2026-12-27

### 中文

- **修复 `rc1_postpack.py` NumPy 数组真值异常**：修复第 709 / 720 行对 `refill_vectors` 使用 `or` 判空在 `ndarray` 输入下触发 `ValueError` 被吞掉回退的缺陷，改为显式 `is None` 判空。
- **恢复与 3.3.0 冻结 R4 / L2 特征 100% 对齐**：回撤 3.4.0 中未受开关约束且会偏移冻结 R4 特征分布的词法/助手双窗/图 `max_df` 改动（该类召回侧特征升级归入后续 3.5.0 统一验证）；完整保留 3.4.0 的无损扩容（L1A/L1B + P2 单调门控 + S1 装后补充召回）以及会话键坍塌、局部缺向量零填充与全库余弦防 Top-30 截断修复。设为 `STENO_34_ENABLED=0` 即可与 `3.3.0` 逐包字节级一致。
- **CI 单测全绿修复**：修复 Steno v3 默认启用后遗留的 17 项历史单测环境/子类钩子兼容问题。

### English

- **Fixed `rc1_postpack.py` NumPy ndarray truth-value bug**: replaced `(refill_vectors.get(...) ...) or ...` with explicit `is None` checks at lines 709 and 720 so ndarray vectors never trigger silent fallback exceptions.
- **Restored 100% frozen R4 / L2 feature parity with 3.3.0**: reverted the always-on lexical/dual-window/graph-`max_df` changes from 3.4.0 that shifted frozen R4 feature distributions (deferred to 3.5.0 with dedicated reranker/pool verification), while retaining lossless L1A/L1B compaction, P2 monotonic soft-gating, post-pack S1 recall, session-key collapse fix, per-row zero-padding, and full-corpus cosine scoring. Setting `STENO_34_ENABLED=0` restores byte-identical 3.3.0 packet parity.
- **Full CI green**: resolved all 17 pre-existing upstream unit-test compatibility issues under default Steno v3.

## 3.4.0 · 2026-12-27

### 中文

- **无损扩容与补充召回（`rc1.2`，默认 `STENO_34_ENABLED=1`）**：
  - **严格双射 L1A/L1B 无损头压缩**（`STENO_34_L1_MODE=bijective`，默认开启）：在原话、来源标识、切片偏移、日期锚点与时序全保真的前提下，折叠同包内重复的时间前缀与冗余通道标签，并对齐 L4 渲染器 `(timestamp, turn, item_id)` 锚点顺序，释放额外正文预算。
  - **P2 严格单调软门控**（`STENO_34_P2_MONOTONE=1`，默认开启）：修复 3.3.0 阶跃门控在候选区间 `17..offers-1` 处的断崖问题，在不超过 4,500 硬预算且严格保留已交付主包的前提下平滑回收余量。
  - **装后 S1 补充召回（`rc1_postpack.py`）**：利用释放预算，基于双审回执在零破坏原有交付内容的前提下安全补充遗漏的高相关证据；撤权与硬预算始终优先。设为 `STENO_34_ENABLED=0` 即可一键回退至 3.3.0 行为，无需迁移数据。
- **多路召回与热路径 P0-A 缺陷修复**：
  - **会话键归一修复**：在 `v12_bridge.py` 与 `startup.py` 中显式写入 `session` / `session_id`，并在 `multipath_recall.py` 启用 `session` → `session_id` → `date` 回退，消除同日多文件误并入同一会话的坍塌问题。
  - **局部缺向量不整库清零 & 突破 Top-30 向量截断**：单条记录缺向量时改为逐行零填充而非整库丢弃 `candidate_vecs`；在 `search.py` 对可见证据补全全库余弦分数，消除 `HYBRID_CANDIDATES=30` 之外的向量分数归零截断。
  - **中文分词停用词净化、双窗助手索引与核心实体软 IDF 保留**：过滤高频虚词与边界助词，对长助手回复采用首 900 + 尾 600 双窗索引，并以 `max_df = max(55, int(0.25*N))`、`degree_gamma=0.85` 防止核心高频实体被误砍。
- **兼容性与发布范围**：沿用 3.3.0 的 R4 重排与 RB10 剪枝权重（新重排迭代模型留待后续版本），`reme-ai` Python 包版本保持 `0.4.3`，请以发布页 `SHA256SUMS.txt` 区分构建。

### English

- **Lossless Budget Expansion & Post-Pack Supplementary Recall (`rc1.2`, `STENO_34_ENABLED=1` by default)**:
  - **Bijective L1A/L1B lossless header compaction** (`STENO_34_L1_MODE=bijective` by default): compacts repeated timestamp prefixes and redundant channel markers while preserving verbatim utterances, source IDs, offsets, date anchors, and L4 `(timestamp, turn, item_id)` chronological ordering.
  - **P2 strictly monotonic S3 soft-gating** (`STENO_34_P2_MONOTONE=1` by default): removes the 3.3.0 step-gate cliff across `17..offers-1` candidates while keeping the 4,500 hard token cap and `BaseDelivered` strictly intact.
  - **Post-pack S1 supplementary recall (`rc1_postpack.py`)**: uses reclaimed budget with dual-audit verification to append missed high-relevance evidence without touching already delivered content; revocation and the hard token cap always take precedence. Set `STENO_34_ENABLED=0` in the reader process to restore 3.3.0 behavior on the next read without any data migration.
- **Multipath Recall & Hot-Path P0-A Bugfixes**:
  - **Session-key collapse fix**: populate explicit `session` / `session_id` in `v12_bridge.py` and `startup.py`, and honor `session` → `session_id` → `date` fallback in `multipath_recall.py` so multiple same-day notes no longer collapse into a single session bucket.
  - **Partial-embedding zero-pad & full-corpus cosine scoring**: per-row zero-padding replaces all-or-nothing `candidate_vecs = None` wipes when any single chunk lacks an embedding; `search.py` computes full-corpus cosine scores over visible evidence so records beyond `HYBRID_CANDIDATES=30` are not clamped to `0.0`.
  - **CJK stopword hygiene, dual-window assistant indexing & soft-IDF entity retention**: filters CJK functional stopwords/boundary particles, indexes `head[:900] + tail[-600:]` of assistant replies, and uses `max_df = max(55, int(0.25*N))` with `degree_gamma=0.85` to preserve core entities.
- **Compatibility**: Retains the proven 3.3.0 R4 reranker and RB10 pruner weights (next-gen reranker iteration deferred to a future release). The Python package version stays `reme-ai 0.4.3`; distinguish builds by `SHA256SUMS.txt`.

## 3.3.0 · 2026-12-27

### 中文

- **均衡回填**（默认 `STENO_BALANCED_REFILL=1`）：以原包已交付证据 `BaseDelivered` 为底线，复用预算余量和助手标题中重复时间占用的空间。补句与新增证据共用一份账本，逐步核验可逆性，不以新换旧。撤权优先。读取进程改为 `0`，下一读即走原路径。
- **L3 接口**：`arbitrate_and_pack` 可显式接收 `pruner` 和 `observer`，将句子打分与最终采纳的可逆折叠记录分开。
- **保留 3.2.1 五项修复**：同行不同片段保留、跨时区更正排序、取消事项过滤、Codex 画像「避免：」标注、DSH 异常队列批次隔离。

### English

- **Balanced refill** (`STENO_BALANCED_REFILL=1` by default) preserves `BaseDelivered`. Restored sentences and new evidence share one budget, using spare room and savings from duplicate assistant timestamps. Each edit must be reversible; revocation takes precedence. Set the flag to `0` in the reader process for the original path on the next read.
- **L3 API**: `arbitrate_and_pack` takes explicit `pruner` and `observer` callbacks, separating sentence scoring from observation of accepted, reversible folds.
- **All five 3.2.1 fixes retained**: distinct same-line fragments, cross-time-zone correction order, cancelled reminder filtering, Codex persona constraint labels and isolation of invalid DSH queue batches.
