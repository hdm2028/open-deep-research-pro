# LangGraph vs CrewAI vs AutoGen：多 Agent 状态持久化与并发容错架构对比及选型建议

## 一、评估框架与本地规范锚点

本报告以本地知识库中的企业级架构规范为评估基线，核心维度包括：**崩溃边界与幂等语义**（At-Least-Once 下的副作用去重）[E1]、**Checkpointer 分级选型**（按 QPS 与任务时长分档）[E2]、**并发锁粒度拆分**（会话顺序锁 / 干预锁 / 持久化锁分离，禁止全局粗锁包裹 LLM I/O）[E6]、**并行子图容错缺陷修复**[E12]，以及工具调用级幂等缓存 [E13]。三框架均以此为标尺衡量差距。

## 二、LangGraph：BSP 超步模型 + 一等公民 Checkpointer

### 2.1 持久化机制
LangGraph 将 checkpointing 内建于 Pregel 执行循环：每个 super-step 结束、**节点返回后**才落盘状态，通过 `thread_id` + `checkpoint_id` 精确定位续跑点 [E1, E2]。官方 saver 分级明确：`MemorySaver` 仅限调试；SQLite 用于实验/本地；生产推荐 Postgres（连接池 min=5/max=30，行级锁防同 thread 并发写冲突），MongoDB/Redis checkpointer 亦可用于生产 [E2, E51]。本地规范进一步量化：单机 QPS<20 用 `AsyncSqliteSaver`（WAL + busy_timeout=5000ms，序列化 1.8–4.2ms）；QPS≥20 必须切 Postgres；>60s 长程任务禁用内存 saver [E2]。

### 2.2 容错与人机协同
三大原语构成完整容错面：`RetryPolicy`（指数退避）、`TimeoutPolicy`（wall-clock 与 idle 双上限）、`error_handler`（重试耗尽后清理）[E59]。`interrupt()` 暂停依赖 checkpointer 持久化 pending tasks，以 `Command(resume=...)` 恢复，天然支持 human-in-the-loop 与 time-travel [E54, E57]。

### 2.3 关键风险（本地规范强制项）
- **At-Least-Once 重放**：外部副作用已发生但 checkpoint 未落盘即崩溃，恢复会重放该节点。必须以 `idempotency_key = sha256(thread_id + node_name + canonical_args)` 兜底，写型工具与回执同事务 [E1, E13]。
- **状态归约膨胀**：默认 `operator.add` 对需覆写字段（如 `supervisor_messages`）会导致历史线性膨胀触发上下文截断，须自定义 `override_reducer` [E7]。
- **安全红线**：`langgraph-checkpoint` <3.0 的 `JsonPlusSerializer` "json" 模式存在反序列化 RCE（CVE-2025-64439 / GHSA-wwqv-p2pp-99h5，2025-11 披露），且不可用于不可信对象反序列化——生产必须升级 ≥3.0 并隔离 checkpoint 存储访问权限 [E46, E47, E48, E49]。

### 2.4 社区动态
2025-09 v1.0 alpha → 2025-10-22 v1.0 正式发布，无破坏性变更，durable execution（pause/crash/resume）成为核心卖点；配套 LangSmith Agent Server 提供托管任务队列与运行隔离 [E38, E40, E42, E45]。

## 三、CrewAI：任务输出回放 + Flow 级 @persist

CrewAI 的持久化是**两层拼装**而非统一执行日志：

1. **Crew 层**：`kickoff_task_outputs_storage` 将各 task 输出写入 SQLite，支持 `crewai replay` 从最近一次 kickoff 的指定 task 重放 [E30, E31, E32]。这是**任务粒度**恢复——task 内部的多轮 agent 推理不可细分续跑，崩溃后整个 task 重执行，副作用去重需业务自理。
2. **Flow 层**：`@persist` 装饰器提供结构化状态持久化，默认 SQLite 后端（`flow/persistence/sqlite.py`），可自定义后端；官方 skills 仓库给出 persistence-and-checkpoints 参考实现 [E22, E23, E25]。v1.15.x 起文档新增独立 Checkpointing 章节，表明其正向细粒度断点演进 [E24]。

**容错短板**：无内建节点级 RetryPolicy/TimeoutPolicy 等价物；并发控制依赖 Flow 的 `or_`/`and_` 路由语义，缺乏 LangGraph 式行级锁与 pending writes 机制。对照本地规范，其 replay 属 At-Least-Once 且无幂等键约定，接入前必须外挂工具级幂等缓存 [E13]。托管版 CrewAI Platform 提供 kickoff 编排，但容错细节黑盒 [E33]。

## 四、AutoGen / AG2 / Microsoft Agent Framework：Actor 模型的分裂与收敛

AutoGen 0.4 重构为 actor 消息传递模型，状态恢复靠显式 `save_state`/`load_state`——**应用层快照**而非执行日志，消息在途丢失、恰好一次投递均无保证，分布式 gRPC runtime 解决的是扩展性而非 durable execution。

社区已发生关键分裂与收敛：
- **AG2 分叉**（ag2ai/ag2）延续 0.2 API 路线独立迭代 [E34, E35, E36]；
- **微软主线**于 2025-10 将 AutoGen 与 Semantic Kernel 合并为 **Microsoft Agent Framework**，官方发布 AutoGen 迁移指南，workflow 引入 checkpoint 与 durable execution 能力，AutoGen 本体进入维护态 [E26, E27, E28, E29]。第三方 2026 年对比亦确认 AG2 迁移已成选型必答题 [E37]。

**结论**：新项目直接选 AutoGen 0.4 原生 API 有 stranded 风险；若走微软生态应选 Agent Framework，但其 checkpoint 成熟度与本地规范要求的幂等/锁粒度条款仍需逐项验证。

## 五、横向对比表

| 维度 | LangGraph | CrewAI | AutoGen→MAF / AG2 |
|---|---|---|---|
| 持久化粒度 | super-step/节点级，pending writes [E1] | task 输出级 + Flow 状态级 [E24, E31] | 显式 save/load_state；MAF workflow checkpoint [E29] |
| 生产后端 | Postgres/Redis/MongoDB，行级锁 [E2, E51] | SQLite 默认，可自定义 [E25] | MAF 依托 Azure 生态 [E28] |
| 崩溃语义 | At-Least-Once，需幂等键 [E1] | replay 整 task 重放 [E30] | 快照间隙消息丢失 |
| 内建容错 | Retry/Timeout/error_handler [E59] | 无等价原语 | actor 隔离，重试自建 |
| HITL 中断续跑 | interrupt+Command 原生 [E54] | Flow 手动实现 | MAF 支持中 |
| 已知安全债 | <3.0 反序列化 RCE，须升级 [E48] | — | 生态分裂迁移成本 [E37] |

## 六、选型建议

1. **长程、高并发、强合规工作流（默认推荐 LangGraph v1.0+）**：唯一同时满足本地规范的节点级续跑、锁粒度拆分与三原语容错的框架 [E2, E6, E59]。落地清单：Postgres saver + checkpoint≥3.0 + override_reducer + 幂等键三件套 [E1, E7, E48]，并按规范修复并行子图容错缺陷 [E12]。
2. **角色协作型中短任务、快速交付**：CrewAI Flows + `@persist`，接受 task 级重放粒度，外挂幂等缓存补齐规范缺口 [E22, E13]。
3. **微软/Azure 深度绑定或已有 AutoGen 资产**：迁移至 Microsoft Agent Framework 而非留守 AutoGen；AG2 仅在需要 0.2 API 兼容性时选用 [E29, E34]。
4. **通用红线**：三者均为 At-Least-Once 世界，任何写副作用工具必须幂等化后才可上线 [E1, E13]。

### Sources
- [E1] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 3. 崩溃边界与幂等风险（At-Least-Once 语义）: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c4
- [E2] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 2. Checkpointer 选型与断点恢复: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c3
- [E6] 长程 Agent 生产级服务化：FastAPI + SSE 断连续传与事务幂等 - 2. 并发锁粒度拆分（避免全局粗锁阻塞）: local://knowledge_base/08_fastapi_sse_and_idempotent_recovery.md#c3
- [E7] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 1. 状态归约与子图隔离: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c2
- [E12] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 4. 并行子图容错缺陷与修复: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c5
- [E13] 长程 Agent 生产级服务化：FastAPI + SSE 断连续传与事务幂等 - 3. 工具调用级幂等缓存: local://knowledge_base/08_fastapi_sse_and_idempotent_recovery.md#c4
- [E22] skills/skills/build-flow/references/persistence-and ... - GitHub: https://github.com/crewAIInc/skills/blob/main/skills/build-flow/references/persistence-and-checkpoints.md
- [E23] Flows - CrewAI: https://docs.crewai.com/en/concepts/flows
- [E24] Checkpointing - CrewAI: https://docs.crewai.com/v1.15.44/en/concepts/checkpointing
- [E25] crewAI/lib/crewai/src/crewai/flow/persistence/sqlite.py at ...: https://github.com/crewAIInc/crewAI/blob/main/lib/crewai/src/crewai/flow/persistence/sqlite.py
- [E26] Semantic Kernel and Microsoft Agent Framework: https://devblogs.microsoft.com/agent-framework/semantic-kernel-and-microsoft-agent-framework/
- [E27] Semantic Kernel + AutoGen = Open-Source 'Microsoft Agent ...: https://visualstudiomagazine.com/articles/2025/10/01/semantic-kernel-autogen--open-source-microsoft-agent-framework.aspx
- [E28] Microsoft Agent Framework Overview | Microsoft Learn: https://learn.microsoft.com/en-us/agent-framework/overview/
- [E29] AutoGen to Microsoft Agent Framework Migration Guide: https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-autogen/
- [E30] Replay Tasks from Latest Crew Kickoff - CrewAI: https://docs.crewai.com/v1.15.40/en/learn/replay-tasks-from-latest-crew-kickoff
- [E31] crewAI/lib/crewai/src/crewai/memory/storage/kickoff_task ...: https://github.com/crewAIInc/crewAI/blob/main/lib/crewai/src/crewai/memory/storage/kickoff_task_outputs_storage.py
- [E32] crewAI/lib/crewai/src/crewai/utilities/task_output_storage ...: https://github.com/crewAIInc/crewAI/blob/main/lib/crewai/src/crewai/utilities/task_output_storage_handler.py
- [E33] Kickoff Crew - CrewAI Platform: https://docs-platform.crewai.com/platform/en/guides/kickoff-crew
- [E34] GitHub - ag2ai/ag2: AG2 (formerly AutoGen): The Open-Source ...: https://github.com/ag2ai/ag2
- [E35] AG2 Releases - Version History & Changelog | AG2: https://www.ag2.ai/developers/releases
- [E36] Issues · ag2ai/ag2 · GitHub: https://github.com/ag2ai/ag2/issues
- [E37] LangGraph vs AutoGen 2027: AG2 Migration | Alice Labs: https://alicelabs.ai/en/insights/langgraph-vs-autogen-2026
- [E38] LangChain & LangGraph 1.0 alpha releases: https://www.langchain.com/blog/langchain-langchain-1-0-alpha-releases
- [E40] LangChain and LangGraph Agent Frameworks Reach v1.0 Milestones: https://www.langchain.com/blog/langchain-langgraph-1dot0
- [E42] LangGraph Durable Execution: Pause, Crash, Resume (2026): https://www.skakarh.com/blog/langgraph-durable-execution
- [E45] LangSmith Agent Server - Docs by LangChain: https://docs.langchain.com/langsmith/agent-server
- [E46] JsonPlusSerializer | langgraph.checkpoint | LangChain Reference: https://reference.langchain.com/python/langgraph.checkpoint/serde/jsonplus/JsonPlusSerializer
- [E47] Unsafe JSON deserialization in LangGraph checkpoint loading: https://github.com/langchain-ai/langgraph/security/advisories/GHSA-fjq
