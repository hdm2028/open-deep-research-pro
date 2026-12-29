# 多 Agent 并行调度、查询去重与限流策略

> 文档编号：KB-MAS-06 | 更新日期：2026-07 | 适用范围：Supervisor-Worker 调研架构

## 1. Supervisor-Researcher 模式的三大并发陷阱
在典型的总控-并行研究员架构中（如 `open_deep_research`），Supervisor 一次可派发 3–5 个并行 Researcher 子图，常见问题包括：
1. **重复检索风暴（Duplicate Query Storm）**：子任务划分边界重叠（例如子任务 A 查“LangGraph 持久化方案”，子任务 B 查“LangGraph Checkpoint SQLite vs Postgres”），两者高频触发几乎相同的搜索词；
2. **上游 API 限流雪崩（429 Cascade）**：5 个子 Agent × 每轮 3 条查询 = 瞬间 15 个并发搜索与 15 个并行网页摘要 LLM 请求，极易触发搜索源封禁或模型 API 速率限制；
3. **无界串行长尾**：个别子 Agent 陷入低效死循环持续搜到上限，拖垮整个 `asyncio.gather` 的 P95 延迟（木桶效应）。

## 2. 跨子 Agent 语义查询去重（Query Dedup Cache）
在全局运行态引入线程/协程安全的 `QueryDedupRegistry`：
- **精确归一化去重**：小写化、去除标点与多余空白、按词排序生成 canonical key；
- **近似语义去重**：使用轻量词法 Jaccard（阈值 `≥ 0.72`）或 Embedding 余弦相似度（阈值 `≥ 0.88`）比对本轮已执行查询；
- **命中处理**：若命中已有查询且仍在有效期内，**跳过外部搜索与摘要模型调用**，直接返回缓存的 Evidence ID 列表及摘要，并给模型附加提示“该方向已有入池证据，请探索补充视角或直接收敛”。

## 3. 分层并发限流与局部降级
- **两级信号量（Two-Level Semaphore）**：外层限制最大并行子 Agent 数（推荐 `max_concurrent_research_units = 3`），内层对外部搜索工具与 LLM 摘要分别设置独立 `asyncio.Semaphore(max_search=4, max_llm=6)`；
- **指数退避 + Jitter**：对 HTTP 429 / 5xx / 网络超时执行最多 3 次带抖动的指数退避（`base=1.0s, max=8.0s`）；
- **单分支超时兜底**：每个子 Agent 设硬超时（如 90s），超时后立即将已搜到的部分证据交由压缩节点收尾，而非丢弃整个子任务。
