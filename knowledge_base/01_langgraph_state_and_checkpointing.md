# LangGraph 状态编排与 Checkpoint 持久化架构规范

> 文档编号：KB-ARCH-01 | 更新日期：2026-06 | 适用范围：多 Agent 长程工作流

## 1. 状态归约与子图隔离
在 LangGraph `0.5+` 架构中，主图（Parent Graph）与子图（Subgraph）通过 `TypedDict` + `Annotated[list, reducer]` 传递状态。默认 `operator.add` 适合追加型消息历史，但对需要**每轮重置或覆写**的共享字段（如 `supervisor_messages`、`notes`）必须使用自定义 `override_reducer`，否则长程多轮迭代会导致历史笔记线性膨胀并触发上下文截断。

## 2. Checkpointer 选型与断点恢复
生产环境严禁使用内存级 `MemorySaver` 承载超过 60 秒的长程研究任务，推荐按并发规模选型：
- **单机/轻量生产（QPS < 20）**：`AsyncSqliteSaver`（WAL 模式 + `busy_timeout=5000ms`），单次 Checkpoint 序列化开销约 1.8–4.2ms，支持进程重启后按 `thread_id` + `checkpoint_id` 精确续跑。
- **高并发分布式（QPS ≥ 20）**：`AsyncPostgresSaver`（连接池 `min=5, max=30`），配合行级锁避免同一 `thread_id` 并发写入冲突。

## 3. 崩溃边界与幂等风险（At-Least-Once 语义）
LangGraph 的 Checkpointer 在**节点返回后**才会持久化当前 Superstep 状态。如果在“外部工具已产生副作用（如扣费检索、写入订单/工单）”之后、Checkpoint 落盘之前发生进程 OOM 或网络断连，恢复执行会**重放该节点**。
工程兜底方案（详见 `KB-ENG-08`）：
1. 为每次工具调用生成确定性幂等键 `idempotency_key = sha256(thread_id + node_name + canonical_args)`；
2. 读型外部工具（Web Search / 网页抓取）将结果落盘到独立幂等缓存表，节点重放直接命中本地缓存（0 重复 API 扣费）；
3. 写型工具必须将业务写入与命令回执置于同一数据库事务中。

## 4. 并行子图容错缺陷与修复
在并行派发多个子 Agent（如 `asyncio.gather(*subagent_tasks)`）时，如果不传 `return_exceptions=True`，任意单个子 Agent 触发限流（HTTP 429）或超时会立即中断整个协程组，导致其余已完成的并行结果全部丢失。生产规范要求采用 `return_exceptions=True` 单独隔离失败子任务，仅对失败分支执行带退避的局部重试。
