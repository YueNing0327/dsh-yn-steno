# Steno 15：在同一张 graph + rank14 卡上做整块减法

独立的 steno15 扩展不会替换已有版本、切生产或改磁盘索引。仅交付一次 receipt.text。交付文本已完成时间分组、权限和预算验证，不能再压缩、分组或回填。错误时中止，尤其不能把已失去授权的历史文本交出去。

**推荐配置：s15_031_fmt，即 mode="s15_031"、compact=True。** 基准对照使用 mode="rank14"、compact=False。

## 准备

需已有兼容的 Steno 3.5.4 研究副本（repo_354，参考提交 1282a999ca20f0607d0a8755e8437ab811359b95）和本地 [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473) 官方完整快照。模型仅从本地加载，禁止远程代码，遵守上游许可。校验整个 zip 的 SHA-256 再解压到空目录。宿主模块、权重和代码的逐项指纹见 steno15/manifest.json。

使用安装好宿主依赖的 Python 环境，在解压根目录执行合成冒烟：

    python -B -I -X utf8 smoke.py --repo "/path/to/repo_354" --backbone "/path/to/Qwen3-Reranker-0.6B" --device cuda

若宿主依赖放在另一套可信的同版解释器环境中，附加 --host-site 指向其 site-packages。使用 CUDA 需要 BF16，CPU 需显式指定 --device cpu，推理较慢。Windows 自测仅用一个逻辑核、单线程。

## 调用

将解压目录及宿主根目录加入专用 Python 进程的模块搜索路径。由宿主先执行 L0 准入并构建 AuthorizedView，只在同一批授权记录上构建五轨 Unified 快照和召回结果。传入的时间、查询、向量、截止轮和来源版本必须属于同一请求。多子查询按原顺序提供各自的输入，不共享不同用户的数据。

    import os
    os.environ["STENO_BALANCED_REFILL"] = "1"
    from steno15.scorer import Online
    from steno15.bridge import run_view

    engine = Online(backbone_dir, device="cuda")
    inputs = [dict(pool=(snapshot, retrieval), evidence_map=authorized_evidence,
                   query=view.query, q_vec=query_vector, now=view.now,
                   cutoff_turn=view.cutoff_turn, top_k=18,
                   preserve_last_id=last_authorized_id)]
    receipt, stats = run_view(engine, view, inputs, mode="s15_031", compact=True,
                              refill_vectors=authorized_vectors)
    if not receipt.commit_ok or receipt.commit_reject_reason:
        raise RuntimeError("delivery rejected")
    text, cost = receipt.text, receipt.final_tokens

## 信号来源与最终交付

- 独立 V4 为当前五轨候选池计算 135 维分数并选前 120 项。初始候选至多 240 项。主干只加载一次。普通检索提示与记忆提示分别计算独立表示，经同一 Student11 双头产生排序分与保留概率；第三视角临时接入最后 4 层 Q/K/V/O 共 16 个 LoRA 分支，重新前向并使用 Student12 双头，完成后还原全部原投影。每条输入最多 1,024 token，前 64 项的同日相邻记录可用于辅助指代判别。
- 每个子查询保存三组各六项信号（排序分、保留概率、主干分差、截断标记、上下文分差、上下文截断标记）与 graph 的最终原分，共 19 项。未覆盖字段为空，不用其他模型或旧分数填充。所有信号由当次请求产生，按子查询与来源 ID 绑定。外部接口不接受打分文件、标签或展示器。
- 先构建关闭旧折叠机制的原生卡，按 V14 rank14 策略，利用时间分组后剩余预算从同一授权池补充原文。此布局是减法的唯一输入。剪枝只可删完整证据块，不得修改保留文本、换序、补回或新增来源；最后按实际可见文本计费，再做动态授权复检。硬预算是 4,500 token 与宿主总预算中的较小值。
- stats["post"] 的 before_tokens 是减法前已有布局成本，after_tokens 才是最终交付量，不得相加。added_origin_blocks 是上一阶段补入的块数，added_origin_dropped 是其中后被剪掉的数量；added_blocks 在剪枝阶段必须为零。


## 复现默认交付

调用时省略 mode 和 compact 与显式 mode="s15_031", compact=True 等价。前者指定与第四轮相同的整块减法，包含上下文与相关性两个本地判定器、覆盖保护及固定组合规则，后者使用额外的时间展示优化。设置 compact=False 只关闭这一步。对照可用 mode="rank14" 指定零删除：compact=False 输出 V14 基准，compact=True 允许仍然优化展示。时间展示不影响删除列表。没有使用固定的最少删量；遇到需保护的证据可能一块也不删。无需第二张上下文卡。

本地包只读本次模型和请求。既有复核可把同一物理池固定到已有浮点值和顺序；部署不包含此类数据，现场重算的浮点和近分候选次序可能随硬件环境略有变化。

## 复现环境

验证环境为 Python 3.12、PyTorch 2.6.0+cu124、NumPy 2.5.5、Transformers 5.27.1、RTX 4090。smoke.py 使用合成记录，以真实模型分别运行默认、零删除对照，各自开启与关闭时间展示，再检查晚撤权。验证还会拒绝外部打分字段、查询前撤销和来源文本变动。合成材料特意包含大量无关项来触发删除，节省量不是业务数据估计。首次加载会逐项校验权重，建议复用同一模型实例。